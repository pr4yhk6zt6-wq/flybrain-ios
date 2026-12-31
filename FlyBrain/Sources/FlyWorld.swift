//
//  FlyWorld.swift
//  The animal, and the recording of it, as something a phone can hold.
//
//  The geometry is the real Janelia / Google DeepMind *flybody* model
//  (Vaxenburg et al.): 85 meshes scanned from a real animal.
//
//  The poses are no longer a recording. This class carries the meshes, the
//  floor and the lights; `apply(live:)` takes the state of `FlyLiveBody` —
//  the solver running on this device — and poses every node from it, once per
//  display frame. `apply(frame:)` still exists because the mesh geometry and
//  the recorded manifest come out of the same packer, but nothing drives it:
//  the Map screen is not a playback any more.
//
//  The mesh geometry (world.json + fly.bin) and the body asset
//  (fly_body.json, for the physics) are both generated. Run
//  `tools/step4_world.py`, `tools/build_body.py`, then the two pack steps
//  before building, or the world opens with an explanation instead of a fly.
//

import Foundation
import UIKit
import SceneKit

// MARK: - The manifest

/// What `tools/step4_world.py` writes. Mirrors `world/world.json`.
struct WorldManifest: Decodable {
    let legs: [String]
    let floor_z: Double
    let geoms: [WorldGeom]
    let body_geometry: WorldBodyGeometry
    let frames: WorldFrames
    let behaviour: WorldBehaviour?
    let weight: Double
    /// The camera's limits, measured from the animal itself by
    /// `tools/measure_view.py` and written into `world.json`. Optional
    /// because a world written before that tool existed does not carry it, and
    /// such a world gets the conservative fallbacks in `FlyWorld.viewLimits`.
    let view: WorldView?
    /// The smell in the world. See `OdorField` and docs/ASSUMPTIONS.md #26–#29.
    let odor: OdorSpec?
    /// The haltere pair's geometry and constants, written by
    /// `tools/haltere_gyro.py --write`. Optional for the same reason `view` is:
    /// a world that predates the block still loads, and `HaltereGyro` keeps the
    /// defaults the tool measured with.
    let haltere: HaltereSpec?
    /// The wings' geometry and constants, written by
    /// `tools/wing_aero.py --write`. Optional for the same reason `haltere` is:
    /// a world that predates the block still loads, and `WingAero` keeps the
    /// measured defaults it was pinned with.
    let wings: WingSpec?

    /// The odor field's parameters, written by `tools/odor_field.py --write`.
    /// Every field is optional so that a world which predates the block still
    /// loads: `OdorField` applies the tool's own defaults for anything absent.
    struct OdorSpec: Decodable {
        let source_cm: [Double]?
        let wind_cms: [Double]?
        let c0: Double?
        let decay_cm: Double?
        let sigma0_cm: Double?
        let widening: Double?
        let s0_cm: Double?
        let duty: Double?
        let gust_hz: Double?
        let wavenumber: Double?
        let baseline_drive: Double?
    }

    struct WorldView: Decodable {
        let fov_y: Double
        let pane_fov_y: Double
        let body_radius_cm: Double
        let all_radius_cm: Double
        let min_distance_cm: Double
        let home_distance_cm: Double
        let max_distance_cm: Double
        let pane_distance_cm: Double
    }

    struct WorldGeom: Decodable {
        let name: String
        let rgba: [Double]
        /// The mesh scale, which the model needs: the scanned meshes are
        /// about twenty times life size and MuJoCo's geoms carry the factor.
        let size: [Double]
        /// Absent for the parts that are not meshes — the floor, which this
        /// draws itself rather than reading from the file.
        let mesh: Int?
        /// This part's own row in the recorded pose track, written by
        /// `tools/step4_world.py`. Not the node's position in this array: the
        /// floor is a part with no mesh, so anything that counts for itself
        /// while it skips the floor is one ahead of the recording for the
        /// whole animal. Absent only in a manifest written before the field
        /// existed, in which case the counting fallback is what that manifest
        /// was made for.
        let part: Int?
    }

    struct WorldBodyGeometry: Decodable {
        let meshes: [WorldMesh]
        let n_vertex: Int
        let n_face: Int

        struct WorldMesh: Decodable {
            let name: String
            let vert: [Int]        // [offset, count]
            let face: [Int]        // [offset, count]
        }
    }

    struct WorldFrames: Decodable {
        let n: Int
        let parts: Int
        let stride_ms: Int
    }

    struct WorldBehaviour: Decodable {
        let net_displacement: Double?
        let path_length: Double?
        let body_lengths_per_second: Double?
        let foot_contacts_mean: Double?
        let fell_over: Bool?
    }
}

enum WorldLoadError: LocalizedError {
    case missing(String)
    case corrupt(String)

    var errorDescription: String? {
        switch self {
        case .missing(let f):
            return "\(f) is not in the app bundle. Run tools/step4_world.py "
                 + "and tools/pack_world.py, then build again."
        case .corrupt(let why):
            return "The world recording is unreadable: \(why)"
        }
    }
}

// MARK: - The world

/// The animal's body, and every pose of it that was recorded.
///
/// Built once, on a background thread, then handed to the UI: `@unchecked
/// Sendable` records that the handover is a transfer of ownership, not
/// sharing.
struct RoomObstacle {
    let name: String
    let min: SIMD3<Float>
    let max: SIMD3<Float>
    let color: SIMD3<UInt8>
    let solid: Bool
}

final class FlyWorld: @unchecked Sendable {
    /// 5x scale room so the fly looks realistically small inside the room while
    /// remaining easy to inspect with the orbit camera.
    static let roomScale: Float = 5.0
    static let roomHalfW: Float = 1.00 * roomScale
    static let roomHalfD: Float = 0.80 * roomScale
    static let roomHeight: Float = 1.12 * roomScale
    private(set) var roomObstacles: [RoomObstacle] = []
    var worldFloorZ: Float { floorZ }

    let manifest: WorldManifest

    /// The scene: the animal, a floor, three lights. Nothing else.
    let scene = SCNScene()

    /// Where the camera may sit, and where it starts.
    ///
    /// These are not preferences and they are not constants in this file any
    /// more. IMG_2715 is the screenshot of what the old `minDistance = 0.22`
    /// did on a phone: at 0.22 cm a 38° lens sees a window 0.70 mm wide, the
    /// animal's body is 1.24 mm, and 29.7% of the body's vertices were inside
    /// the frustum — a thorax filling the screen with legs and wings crossing
    /// it at angles, which reads as "the model is in pieces" when the model is
    /// fine. `tools/measure_view.py` measures the animal out of this same
    /// asset and writes the distances into `world.json`; `tools/audit_view.py
    /// --gate` fails the build if any camera the app can reach crops the body.
    /// The fallbacks are the v0.7 numbers, so an old world still loads.
    struct ViewLimits {
        let min: Double
        let home: Double
        let max: Double
        let pane: Double
        let fovY: Double
        let paneFovY: Double
    }

    let viewLimits: ViewLimits

    /// The smell, in the same frame as the meshes. The animal samples it at its
    /// own antennae; `WorldModel` is what actually calls it, once per frame.
    var odorField: OdorField
    /// What the gyro is built from (`WorldView.attachCord`). Kept as the spec
    /// rather than as a `HaltereGyro`, because the cord owns the filter state.
    let haltereSpec: HaltereSpec?
    /// The wings (item 6), from the same file.
    let wingSpec: WingSpec?

    /// One node per mesh-bearing part, in the order they appear in the
    /// recording, so a frame index can pose them directly.
    private(set) var nodes: [SCNNode] = []
    /// Which row of the recorded pose track each node reads, index-aligned
    /// with `nodes`. The manifest's `part`, or — for a manifest written
    /// before that field existed — the same count this file used to keep.
    private var partOf: [Int] = []
    /// How many vertices each node's mesh carries, index-aligned with `nodes`.
    /// The rig centres itself on where the geometry is: the legs, wings and
    /// bristles are many parts with small meshes, and a mean that counts them
    /// equally sits off the animal by about a third of a body radius.
    private var weightOf: [Float] = []

    private var framesData = Data()
    /// node index -> index into the body asset's `visual` array, built once
    /// by name on the first live pose.
    private var liveIndex: [Int]?
    private let floorZ: Float
    private var frameCount: Int
    private let partCount: Int
    private let frameHz: Int

    init(bundle: Bundle = .main) throws {
        func locate(_ name: String, _ ext: String) -> URL? {
            bundle.url(forResource: name, withExtension: ext)
                ?? bundle.url(forResource: name, withExtension: ext,
                              subdirectory: "World")
                ?? bundle.url(forResource: "World/\(name)", withExtension: ext)
        }

        guard let jsonURL = locate("world", "json") else {
            throw WorldLoadError.missing("world.json")
        }
        guard let bodyURL = locate("fly", "bin") else {
            throw WorldLoadError.missing("fly.bin")
        }
        // The recorded pose track is optional now: the Map screen steps the
        // solver instead of playing it back, and a build without the seven
        // megabyte recording is a smaller build, not a broken one.
        let framesURL = locate("frames", "bin")

        let manifest = try JSONDecoder().decode(
            WorldManifest.self, from: try Data(contentsOf: jsonURL))
        let bodyData = try Data(contentsOf: bodyURL, options: .mappedIfSafe)
        if let framesURL {
            framesData = (try? Data(contentsOf: framesURL, options: .mappedIfSafe)) ?? Data()
        }

        let nV = manifest.body_geometry.n_vertex
        let nF = manifest.body_geometry.n_face
        let expectBody = (nV * 3 + nV * 3 + nF * 3) * 4
        guard bodyData.count >= expectBody else {
            throw WorldLoadError.corrupt("fly.bin is \(bodyData.count) bytes, "
                                         + "expected \(expectBody)")
        }
        let stride = manifest.frames.parts * 7
        let expectFrames = manifest.frames.n * stride * 4
        if !framesData.isEmpty && framesData.count < expectFrames {
            throw WorldLoadError.corrupt("frames.bin is "
                + "\(framesData.count) bytes, expected \(expectFrames)")
        }


        self.manifest = manifest
        if let v = manifest.view {
            self.viewLimits = ViewLimits(min: v.min_distance_cm,
                                         home: v.home_distance_cm,
                                         max: v.max_distance_cm,
                                         pane: v.pane_distance_cm,
                                         fovY: v.fov_y,
                                         paneFovY: v.pane_fov_y)
        } else {
            self.viewLimits = ViewLimits(min: 0.82, home: 1.0, max: 2.5,
                                         pane: 0.306, fovY: 38, paneFovY: 50)
        }
        self.odorField = OdorField(spec: manifest.odor)
        self.haltereSpec = manifest.haltere
        self.wingSpec = manifest.wings
        self.floorZ = Float(manifest.floor_z)
        self.frameCount = framesData.isEmpty ? 0 : manifest.frames.n
        self.partCount = manifest.frames.parts
        self.frameHz = max(1, 1000 / max(1, manifest.frames.stride_ms))

        let geometries = FlyWorld.buildGeometries(manifest: manifest,
                                                  data: bodyData)

        let animal = SCNNode()
        animal.name = "animal"
        scene.rootNode.addChildNode(animal)

        for geom in manifest.geoms {
            guard let m = geom.mesh, m < geometries.count else { continue }
            let node = SCNNode(geometry: geometries[m])
            weightOf.append(Float(manifest.body_geometry.meshes[m].vert[1]))
            node.name = geom.name
            // The mesh vertices are in model centimetres; the geom's world
            // transform comes from the pose. Any non-unit scale here would be
            // the geom_size bug in docs/AUDIT.md §0, so pin it to 1.
            node.scale = SCNVector3(1, 1, 1)
            // The colour is on the part's material, not on the geom: flybody
            // names its materials — body, red, ocelli, black, brown,
            // membrane — and the geom's own rgba is left at default grey.
            let material = SCNMaterial()
            material.lightingModel = .lambert
            let c = geom.rgba
            let r = c.count > 0 ? CGFloat(c[0]) : 0.6
            let g = c.count > 1 ? CGFloat(c[1]) : 0.6
            let b = c.count > 2 ? CGFloat(c[2]) : 0.6
            let a = c.count > 3 ? CGFloat(c[3]) : 1.0
            material.diffuse.contents = UIColor(red: r, green: g, blue: b,
                                                alpha: a)
            material.isDoubleSided = true
            if a < 0.99 {                        // the wings are translucent
                material.transparency = a
                material.writesToDepthBuffer = false
            }
            node.geometry?.materials = [material]
            animal.addChildNode(node)
            nodes.append(node)
            partOf.append(geom.part ?? nodes.count - 1)
        }

        self.roomObstacles = FlyWorld.dress(scene: scene, floorZ: floorZ)
        FlyWorld.markOdor(in: scene, at: odorField.source, z: floorZ)
        apply(frame: 0)
    }

    // MARK: - Geometry

    /// One SCNGeometry per mesh, built once from the packed binary.
    private static func buildGeometries(manifest: WorldManifest,
                                        data: Data) -> [SCNGeometry] {
        let nV = manifest.body_geometry.n_vertex
        return data.withUnsafeBytes { raw -> [SCNGeometry] in
            guard let base = raw.baseAddress else { return [] }
            let f = base.assumingMemoryBound(to: Float32.self)
            let idxIn = base.assumingMemoryBound(to: Int32.self)
            return manifest.body_geometry.meshes.map { def -> SCNGeometry in
                let vo = def.vert[0], vn = def.vert[1]
                let fo = def.face[0], fn = def.face[1]

                var verts = [Float32](repeating: 0, count: vn * 3)
                var norms = [Float32](repeating: 0, count: vn * 3)
                for k in 0..<(vn * 3) {
                    verts[k] = f[vo * 3 + k]
                    norms[k] = f[nV * 3 + vo * 3 + k]
                }
                // The file indexes with Int32 into the whole model; SceneKit
                // indexes with UInt32 into this mesh.
                var idx = [UInt32]()
                idx.reserveCapacity(fn * 3)
                for k in 0..<(fn * 3) {
                    let global = Int(idxIn[nV * 6 + fo * 3 + k])
                    let local = global - vo
                    idx.append((local >= 0 && local < vn) ? UInt32(local) : 0)
                }

                let vs = SCNGeometrySource(
                    data: Data(bytes: &verts, count: verts.count * 4),
                    semantic: .vertex, vectorCount: vn,
                    usesFloatComponents: true, componentsPerVector: 3,
                    bytesPerComponent: 4, dataOffset: 0, dataStride: 12)
                let ns = SCNGeometrySource(
                    data: Data(bytes: &norms, count: norms.count * 4),
                    semantic: .normal, vectorCount: vn,
                    usesFloatComponents: true, componentsPerVector: 3,
                    bytesPerComponent: 4, dataOffset: 0, dataStride: 12)
                let el = SCNGeometryElement(
                    data: Data(bytes: &idx, count: idx.count * 4),
                    primitiveType: .triangles, primitiveCount: fn,
                    bytesPerIndex: 4)
                return SCNGeometry(sources: [vs, ns], elements: [el])
            }
        }
    }

    /// A grid on the ground, so that distance is visible. Drawn as lines
    /// rather than a texture: the spacing is then exactly what it says.
    private static func grid(extent: Float, step: Float,
                             z: Float) -> SCNNode {
        let n = Int(extent / step)
        var pts: [Float] = []
        for i in -n...n {
            let t = Float(i) * step
            pts.append(contentsOf: [-extent, t, z, extent, t, z])
            pts.append(contentsOf: [t, -extent, z, t, extent, z])
        }
        var idx = [UInt32]()
        idx.reserveCapacity(pts.count / 3)
        for k in 0..<(pts.count / 3) { idx.append(UInt32(k)) }

        let source = SCNGeometrySource(
            data: Data(bytes: &pts, count: pts.count * 4),
            semantic: .vertex, vectorCount: pts.count / 3,
            usesFloatComponents: true, componentsPerVector: 3,
            bytesPerComponent: 4, dataOffset: 0, dataStride: 12)
        let element = SCNGeometryElement(
            data: Data(bytes: &idx, count: idx.count * 4),
            primitiveType: .line, primitiveCount: idx.count / 2,
            bytesPerIndex: 4)

        // Dark enough to read against the 0.82 floor and the 0.965 sky: the
        // grid is how a viewer knows the animal is standing on something.
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = UIColor(white: 0.60, alpha: 1)

        let node = SCNNode(geometry: SCNGeometry(sources: [source],
                                                 elements: [element]))
        node.name = "grid"
        node.geometry?.materials = [material]
        return node
    }

    /// The floor it stands on, a grid, and three lights. Nothing else is in
    /// the world, on purpose: the animal is the subject.
    ///
    /// The ground is deliberately darker than the sky. It used to be 0.93 — a
    /// white floor with 5% of mirror on it — under a 0.965 background, and the
    /// two are the same colour: as the camera orbits, the floor fills the
    /// screen at some angles and the background fills it at others, so the
    /// screen swaps between grey and white and the ground stops reading as
    /// ground. That is the other thing IMG_2715's screenshot was asked about.
    private static func dress(scene: SCNScene, floorZ: Float) -> [RoomObstacle] {
        // Use SCNPlane (native XY plane, +Z normal) instead of SCNFloor (which
        // defaults to Y-up and stood up vertically like a grey wall cutting the
        // fly and the world in half). Sit 0.001 below the grid to prevent z-fighting.
        let floor = SCNPlane(width: 4.0, height: 4.0)
        floor.firstMaterial?.diffuse.contents = UIColor(white: 0.84, alpha: 1)
        floor.firstMaterial?.roughness.contents = 1.0
        floor.firstMaterial?.isDoubleSided = false
        let floorNode = SCNNode(geometry: floor)
        floorNode.name = "floor"
        floorNode.position = SCNVector3(0, 0, floorZ - 0.001)
        scene.rootNode.addChildNode(floorNode)
        // A grid, so the ground reads as ground and you can see the animal
        // move across it. Squares of a tenth of a body length (0.027 of the
        // 0.27 units the animal is long).
        let grid = FlyWorld.grid(extent: 0.6, step: 0.027, z: floorZ)
        scene.rootNode.addChildNode(grid)

        let key = SCNNode()
        key.light = SCNLight()
        key.light?.type = .directional
        key.light?.intensity = 1300
        key.light?.color = UIColor(red: 1.0, green: 0.97, blue: 0.91, alpha: 1)
        key.position = SCNVector3(0.35, -0.6, 0.9)
        scene.rootNode.addChildNode(key)

        let fill = SCNNode()
        fill.light = SCNLight()
        fill.light?.type = .directional
        fill.light?.intensity = 380
        fill.light?.color = UIColor(red: 0.82, green: 0.88, blue: 1.0,
                                    alpha: 1)
        fill.position = SCNVector3(-0.5, 0.5, 0.2)
        scene.rootNode.addChildNode(fill)

        let ambient = SCNNode()
        ambient.light = SCNLight()
        ambient.light?.type = .ambient
        ambient.light?.intensity = 400
        ambient.light?.color = UIColor.white
        scene.rootNode.addChildNode(ambient)

        scene.background.contents = UIColor(red: 0.965, green: 0.957,
                                            blue: 0.949, alpha: 1)
        return FlyWorld.dressTerrariumRim(in: scene, z: floorZ)
    }

    /// Lightweight perimeter landmarks (moss tufts, pebbles, glass dome ring)
    /// placed cleanly outside the 0.6 cm walking grid so nothing crowds the
    /// animal while grounding the world visually (item 18).
    /// Native Z-up enclosed cozy room (4 walls + floor + ceiling + furniture)
    /// built with pure SceneKit primitives so zero external GLB loader is needed.
    /// Walls & ceiling use inward-facing single-sided planes so orbiting outside
    /// sees cleanly inside while the fly stays enclosed within the room bounds.
    private static func dressTerrariumRim(in scene: SCNScene, z: Float) -> [RoomObstacle] {
        let room = SCNNode()
        room.name = "closed_room_v5"
        var obstacles: [RoomObstacle] = []

        let S: Float = FlyWorld.roomScale
        let W: Float = 2.00 * S   // X width (10.0)
        let D: Float = 1.60 * S   // Y depth (8.0)
        let H: Float = 1.12 * S   // Z ceiling height (5.6)
        let hx = W * 0.5
        let hy = D * 0.5

        func rgb(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat) -> SIMD3<UInt8> {
            SIMD3<UInt8>(UInt8(clamping: Int(r * 255)),
                         UInt8(clamping: Int(g * 255)),
                         UInt8(clamping: Int(b * 255)))
        }

        func mat(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1.0, rough: CGFloat = 0.85, doubleSided: Bool = false) -> SCNMaterial {
            let m = SCNMaterial()
            m.diffuse.contents = UIColor(red: r, green: g, blue: b, alpha: a)
            m.roughness.contents = rough
            m.isDoubleSided = doubleSided
            return m
        }

        func addBox(_ x0: Float, _ y0: Float, _ z0: Float, _ x1: Float, _ y1: Float, _ z1: Float, _ m: SCNMaterial, color: SIMD3<UInt8>, solid: Bool = true, name: String = "") {
            let sx0 = x0 * S, sy0 = y0 * S, sz0 = z0 * S
            let sx1 = x1 * S, sy1 = y1 * S, sz1 = z1 * S
            let g = SCNBox(width: CGFloat(sx1 - sx0), height: CGFloat(sy1 - sy0), length: CGFloat(sz1 - sz0), chamferRadius: 0)
            g.materials = [m]
            let n = SCNNode(geometry: g)
            n.name = name
            n.position = SCNVector3((sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5, z + (sz0 + sz1) * 0.5)
            room.addChildNode(n)
            obstacles.append(RoomObstacle(
                name: name,
                min: SIMD3<Float>(sx0, sy0, z + sz0),
                max: SIMD3<Float>(sx1, sy1, z + sz1),
                color: color,
                solid: solid
            ))
        }

        func addWall(w: Float, h: Float, pos: SCNVector3, euler: SCNVector3, m: SCNMaterial, name: String) {
            let p = SCNPlane(width: CGFloat(w), height: CGFloat(h))
            p.materials = [m]
            let n = SCNNode(geometry: p)
            n.name = name
            n.position = pos
            n.eulerAngles = euler
            room.addChildNode(n)
        }

        // Warm palette matching our v4/v5 preview
        let floorMat   = mat(0.66, 0.50, 0.34, 1.0, rough: 0.90)
        let wallCream  = mat(0.91, 0.89, 0.84, 1.0, rough: 0.92)
        let wallSage   = mat(0.71, 0.78, 0.72, 1.0, rough: 0.92)
        let wallSide   = mat(0.88, 0.85, 0.80, 1.0, rough: 0.92)
        let ceilMat    = mat(0.96, 0.95, 0.92, 1.0, rough: 0.95)
        let trimMat    = mat(0.47, 0.36, 0.26, 1.0, rough: 0.80)
        let winFrame   = mat(0.38, 0.28, 0.20, 1.0, rough: 0.75)
        let winGlass   = mat(0.62, 0.83, 0.96, 0.55, rough: 0.15, doubleSided: true)
        let rugBorder  = mat(0.48, 0.57, 0.50, 1.0, rough: 0.95)
        let rugFill    = mat(0.79, 0.71, 0.60, 1.0, rough: 0.95)
        let tableWood  = mat(0.52, 0.36, 0.23, 1.0, rough: 0.72)
        let tableDark  = mat(0.32, 0.23, 0.15, 1.0, rough: 0.78)
        let counterB   = mat(0.89, 0.90, 0.88, 1.0, rough: 0.65)
        let counterT   = mat(0.42, 0.45, 0.46, 1.0, rough: 0.45)
        let sinkMetal  = mat(0.74, 0.77, 0.79, 1.0, rough: 0.28)
        let potMat     = mat(0.71, 0.42, 0.28, 1.0, rough: 0.88)
        let leafDark   = mat(0.31, 0.53, 0.29, 1.0, rough: 0.85)
        let leafLight  = mat(0.41, 0.64, 0.35, 1.0, rough: 0.85)
        let artFrame   = mat(0.31, 0.23, 0.16, 1.0, rough: 0.78)
        let artCanvas  = mat(0.36, 0.53, 0.61, 1.0, rough: 0.85)
        let artSun     = mat(0.93, 0.73, 0.36, 1.0, rough: 0.70)
        let doorMat    = mat(0.53, 0.38, 0.26, 1.0, rough: 0.75)
        let knobMat    = mat(0.85, 0.73, 0.38, 1.0, rough: 0.25)
        let cordMat    = mat(0.19, 0.20, 0.23, 1.0, rough: 0.80)
        let shadeMat   = mat(0.93, 0.73, 0.42, 1.0, rough: 0.65)
        let bulbMat    = mat(1.00, 0.97, 0.80, 1.0, rough: 0.20)
        bulbMat.emission.contents = UIColor(red: 1.0, green: 0.94, blue: 0.72, alpha: 1.0)

        // Floor (facing +Z upward) & Ceiling (facing -Z downward)
        addWall(w: W, h: D, pos: SCNVector3(0, 0, z - 0.002), euler: SCNVector3(0, 0, 0), m: floorMat, name: "room_floor")
        addWall(w: W, h: D, pos: SCNVector3(0, 0, z + H), euler: SCNVector3(Float.pi, 0, 0), m: ceilMat, name: "room_ceiling")

        // 4 inward-facing one-way walls
        addWall(w: W, h: H, pos: SCNVector3(0, hy, z + H * 0.5), euler: SCNVector3(Float.pi / 2, 0, 0), m: wallSage, name: "room_wall_back")
        addWall(w: W, h: H, pos: SCNVector3(0, -hy, z + H * 0.5), euler: SCNVector3(-Float.pi / 2, 0, 0), m: wallCream, name: "room_wall_front")
        addWall(w: D, h: H, pos: SCNVector3(-hx, 0, z + H * 0.5), euler: SCNVector3(0, Float.pi / 2, 0), m: wallSide, name: "room_wall_left")
        addWall(w: D, h: H, pos: SCNVector3(hx, 0, z + H * 0.5), euler: SCNVector3(0, -Float.pi / 2, 0), m: wallSide, name: "room_wall_right")

        // Baseboards
        let bh: Float = 0.044
        let bt: Float = 0.016
        addBox(-1.0 + bt, 0.8 - bt, 0.001, 1.0 - bt, 0.8 - 0.001, bh, trimMat, color: rgb(0.47, 0.36, 0.26), solid: false, name: "bb_back")
        addBox(-1.0 + bt, -0.8 + 0.001, 0.001, 1.0 - bt, -0.8 + bt, bh, trimMat, color: rgb(0.47, 0.36, 0.26), solid: false, name: "bb_front")
        addBox(-1.0 + 0.001, -0.8 + bt, 0.001, -1.0 + bt, 0.8 - bt, bh, trimMat, color: rgb(0.47, 0.36, 0.26), solid: false, name: "bb_left")
        addBox(1.0 - bt, -0.8 + bt, 0.001, 1.0 - 0.001, 0.8 - bt, bh, trimMat, color: rgb(0.47, 0.36, 0.26), solid: false, name: "bb_right")

        // Closed window on left wall (-X)
        addWall(w: 0.68 * S, h: 0.46 * S, pos: SCNVector3(-hx + 0.008 * S, 0, z + 0.63 * S), euler: SCNVector3(0, Float.pi / 2, 0), m: winGlass, name: "window_glass")
        addBox(-1.0 + 0.012, -0.36, 0.38, -1.0 + 0.032, 0.36, 0.40, winFrame, color: rgb(0.38, 0.28, 0.20), solid: false, name: "win_bot")
        addBox(-1.0 + 0.012, -0.36, 0.86, -1.0 + 0.032, 0.36, 0.88, winFrame, color: rgb(0.38, 0.28, 0.20), solid: false, name: "win_top")
        addBox(-1.0 + 0.012, -0.36, 0.40, -1.0 + 0.032, -0.34, 0.86, winFrame, color: rgb(0.38, 0.28, 0.20), solid: false, name: "win_l")
        addBox(-1.0 + 0.012, 0.34, 0.40, -1.0 + 0.032, 0.36, 0.86, winFrame, color: rgb(0.38, 0.28, 0.20), solid: false, name: "win_r")

        // Closed door on right wall (+X)
        addBox(1.0 - 0.020, -0.18, 0.002, 1.0 - 0.002, 0.18, 0.82, doorMat, color: rgb(0.53, 0.38, 0.26), solid: false, name: "room_door")
        addBox(1.0 - 0.040, -0.14, 0.38, 1.0 - 0.020, -0.11, 0.42, knobMat, color: rgb(0.85, 0.73, 0.38), solid: false, name: "door_knob")

        // Wall art on back wall (+Y)
        addBox(0.22, 0.8 - 0.020, 0.54, 0.62, 0.8 - 0.004, 0.86, artFrame, color: rgb(0.31, 0.23, 0.16), solid: false, name: "art_frame")
        addBox(0.25, 0.8 - 0.030, 0.57, 0.59, 0.8 - 0.020, 0.83, artCanvas, color: rgb(0.36, 0.53, 0.61), solid: false, name: "art_canvas")
        addBox(0.45, 0.8 - 0.038, 0.69, 0.54, 0.8 - 0.030, 0.78, artSun, color: rgb(0.93, 0.73, 0.36), solid: false, name: "art_sun")

        // Area rug (flat visual, non-blocking)
        addBox(-0.62, -0.46, 0.001, 0.30, 0.34, 0.003, rugBorder, color: rgb(0.48, 0.57, 0.50), solid: false, name: "rug_border")
        addBox(-0.58, -0.42, 0.003, 0.26, 0.30, 0.005, rugFill, color: rgb(0.79, 0.71, 0.60), solid: false, name: "rug_fill")

        // Side dining table (solid AABB so the fly collides and can't pass through!)
        let tx0: Float = -0.82, tx1: Float = -0.26, ty0: Float = -0.22, ty1: Float = 0.26, th: Float = 0.30
        addBox(tx0, ty0, th - 0.022, tx1, ty1, th, tableWood, color: rgb(0.52, 0.36, 0.23), solid: true, name: "table_top")
        for (lx, ly) in [(tx0 + 0.02, ty0 + 0.02), (tx0 + 0.02, ty1 - 0.045), (tx1 - 0.045, ty0 + 0.02), (tx1 - 0.045, ty1 - 0.045)] {
            addBox(lx, ly, 0.005, lx + 0.025, ly + 0.025, th - 0.022, tableDark, color: rgb(0.32, 0.23, 0.15), solid: true, name: "table_leg")
        }

        // Kitchen counter along back wall (+Y)
        addBox(-0.92, 0.8 - 0.29, 0.002, 0.14, 0.8 - 0.04, 0.35, counterB, color: rgb(0.89, 0.90, 0.88), solid: true, name: "counter_body")
        addBox(-0.94, 0.8 - 0.31, 0.35, 0.16, 0.8 - 0.03, 0.376, counterT, color: rgb(0.42, 0.45, 0.46), solid: true, name: "counter_top")
        addBox(-0.62, 0.8 - 0.24, 0.376, -0.37, 0.8 - 0.08, 0.396, sinkMetal, color: rgb(0.74, 0.77, 0.79), solid: true, name: "counter_sink")
        addBox(-0.82, 0.8 - 0.14, 0.65, -0.22, 0.8 - 0.03, 0.68, tableWood, color: rgb(0.52, 0.36, 0.23), solid: true, name: "wall_shelf")

        // Potted plant in back-right corner
        let px: Float = 0.76, py: Float = 0.58
        addBox(px - 0.064, py - 0.064, 0.002, px + 0.064, py + 0.064, 0.145, potMat, color: rgb(0.71, 0.42, 0.28), solid: true, name: "plant_pot")
        addBox(px - 0.095, py - 0.095, 0.145, px + 0.095, py + 0.095, 0.265, leafDark, color: rgb(0.31, 0.53, 0.29), solid: true, name: "plant_leaf1")
        addBox(px - 0.064, py - 0.064, 0.265, px + 0.064, py + 0.064, 0.370, leafLight, color: rgb(0.41, 0.64, 0.35), solid: true, name: "plant_leaf2")

        // Ceiling pendant lamp
        addBox(-0.008, -0.008, 0.84, 0.008, 0.008, 1.12 - 0.004, cordMat, color: rgb(0.19, 0.20, 0.23), solid: false, name: "lamp_cord")
        addBox(-0.11, -0.11, 0.78, 0.11, 0.11, 0.84, shadeMat, color: rgb(0.93, 0.73, 0.42), solid: true, name: "lamp_shade")
        addBox(-0.032, -0.032, 0.74, 0.032, 0.032, 0.78, bulbMat, color: rgb(1.0, 0.97, 0.80), solid: true, name: "lamp_bulb")

        // Keep floor + walls visible to the fly's compound eyes
        room.enumerateChildNodes { node, _ in
            node.categoryBitMask = 0x2
        }
        scene.rootNode.addChildNode(room)
        return obstacles
    }

    /// Physical AABB collision against room walls, ceiling, and solid furniture.
    /// Pushes `pos` cleanly outside any intersecting box (never a behavioral script).
    func resolveCollision(pos: inout SIMD3<Double>, radius: Double) -> Bool {
        var hit = false
        let maxX = Double(FlyWorld.roomHalfW) - radius
        let maxY = Double(FlyWorld.roomHalfD) - radius
        let maxZ = Double(floorZ + FlyWorld.roomHeight) - radius
        if pos.x > maxX { pos.x = maxX; hit = true }
        if pos.x < -maxX { pos.x = -maxX; hit = true }
        if pos.y > maxY { pos.y = maxY; hit = true }
        if pos.y < -maxY { pos.y = -maxY; hit = true }
        if pos.z > maxZ { pos.z = maxZ; hit = true }

        for obs in roomObstacles where obs.solid {
            let minX = Double(obs.min.x) - radius
            let maxX = Double(obs.max.x) + radius
            let minY = Double(obs.min.y) - radius
            let maxY = Double(obs.max.y) + radius
            let minZ = Double(obs.min.z) - radius
            let maxZ = Double(obs.max.z) + radius
            guard pos.x > minX && pos.x < maxX &&
                  pos.y > minY && pos.y < maxY &&
                  pos.z > minZ && pos.z < maxZ else { continue }
            let dx0 = pos.x - minX, dx1 = maxX - pos.x
            let dy0 = pos.y - minY, dy1 = maxY - pos.y
            let dz0 = pos.z - minZ, dz1 = maxZ - pos.z
            let m = min(min(dx0, dx1), min(min(dy0, dy1), min(dz0, dz1)))
            if m == dz1 { pos.z = maxZ }
            else if m == dx0 { pos.x = minX }
            else if m == dx1 { pos.x = maxX }
            else if m == dy0 { pos.y = minY }
            else if m == dy1 { pos.y = maxY }
            else { pos.z = minZ }
            hit = true
        }
        return hit
    }

    /// Ultra-fast pure-math raycast against the enclosed room, furniture AABBs,
    /// food spot, and thrown looming sphere. Replaces expensive duplicate 3D rendering.
    func raycastRoom(origin o: SIMD3<Float>,
                     dir d: SIMD3<Float>,
                     maxDist: Float = 24.0,
                     foodPos: SIMD3<Float>? = nil,
                     loomPos: SIMD3<Float>? = nil) -> (r: UInt8, g: UInt8, b: UInt8, dist: Float) {
        var bestT = maxDist
        var cr: UInt8 = 230, cg: UInt8 = 226, cb: UInt8 = 216
        let invX: Float = abs(d.x) > 1e-6 ? 1.0 / d.x : 1e9
        let invY: Float = abs(d.y) > 1e-6 ? 1.0 / d.y : 1e9
        let invZ: Float = abs(d.z) > 1e-6 ? 1.0 / d.z : 1e9

        // Floor / ceiling / 4 walls
        if d.z < -1e-6 {
            let t = (floorZ - o.z) / d.z
            if t > 0.01 && t < bestT {
                bestT = t; cr = 168; cg = 128; cb = 87
            }
        } else if d.z > 1e-6 {
            let t = (floorZ + FlyWorld.roomHeight - o.z) / d.z
            if t > 0.01 && t < bestT {
                bestT = t; cr = 245; cg = 242; cb = 235
            }
        }
        if d.y > 1e-6 {
            let t = (FlyWorld.roomHalfD - o.y) / d.y
            if t > 0.01 && t < bestT {
                bestT = t; cr = 181; cg = 199; cb = 184 // back sage wall
            }
        } else if d.y < -1e-6 {
            let t = (-FlyWorld.roomHalfD - o.y) / d.y
            if t > 0.01 && t < bestT {
                bestT = t; cr = 232; cg = 227; cb = 214 // front cream wall
            }
        }
        if d.x < -1e-6 {
            let t = (-FlyWorld.roomHalfW - o.x) / d.x
            if t > 0.01 && t < bestT {
                bestT = t
                let hy = o.y + d.y * t
                let hz = o.z + d.z * t - floorZ
                if abs(hy) < 0.34 * FlyWorld.roomScale && hz > 0.40 * FlyWorld.roomScale && hz < 0.86 * FlyWorld.roomScale {
                    cr = 158; cg = 212; cb = 245 // bright window sky
                } else {
                    cr = 224; cg = 217; cb = 204
                }
            }
        } else if d.x > 1e-6 {
            let t = (FlyWorld.roomHalfW - o.x) / d.x
            if t > 0.01 && t < bestT {
                bestT = t; cr = 224; cg = 217; cb = 204
            }
        }

        // Furniture & decor AABBs
        for obs in roomObstacles {
            let t1 = (obs.min.x - o.x) * invX, t2 = (obs.max.x - o.x) * invX
            let t3 = (obs.min.y - o.y) * invY, t4 = (obs.max.y - o.y) * invY
            let t5 = (obs.min.z - o.z) * invZ, t6 = (obs.max.z - o.z) * invZ
            let tmin = max(max(min(t1, t2), min(t3, t4)), min(t5, t6))
            let tmax = min(min(max(t1, t2), max(t3, t4)), max(t5, t6))
            if tmax >= 0.01 && tmin <= tmax && tmin > 0.01 && tmin < bestT {
                bestT = tmin
                cr = obs.color.x; cg = obs.color.y; cb = obs.color.z
            }
        }

        // Food sphere (bright warm yellow-green)
        if let fp = foodPos {
            let oc = o - fp
            let b = oc.x * d.x + oc.y * d.y + oc.z * d.z
            let c = oc.x * oc.x + oc.y * oc.y + oc.z * oc.z - 0.08 * 0.08
            let disc = b * b - c
            if disc > 0 {
                let t = -b - disc.squareRoot()
                if t > 0.01 && t < bestT {
                    bestT = t; cr = 240; cg = 218; cb = 92
                }
            }
        }

        // Thrown looming sphere (dark high-contrast threat)
        if let lp = loomPos {
            let oc = o - lp
            let b = oc.x * d.x + oc.y * d.y + oc.z * d.z
            let c = oc.x * oc.x + oc.y * oc.y + oc.z * oc.z - 0.14 * 0.14
            let disc = b * b - c
            if disc > 0 {
                let t = -b - disc.squareRoot()
                if t > 0.01 && t < bestT {
                    bestT = t; cr = 34; cg = 30; cb = 36
                }
            }
        }

        // Gentle distance fog/shading so depth reads clearly in both eye cards
        let shade = max(0.35, min(1.0, 1.0 - (bestT / (maxDist * 1.15)) * 0.55))
        return (UInt8(Float(cr) * shade), UInt8(Float(cg) * shade), UInt8(Float(cb) * shade), bestT)
    }

    // MARK: - Posing

    /// Pose the animal at a (possibly fractional) frame index.
    func apply(frame: Double) {
        guard frameCount > 0, !nodes.isEmpty else { return }
        let clamped = min(max(frame, 0), Double(frameCount - 1))
        let i0 = Int(clamped.rounded(.down))
        let i1 = min(i0 + 1, frameCount - 1)
        let t = Float(clamped - Double(i0))
        let stride = partCount * 7

        framesData.withUnsafeBytes { raw in
            let s = raw.bindMemory(to: Float32.self)
            guard s.count >= frameCount * stride else { return }
            let b0 = i0 * stride, b1 = i1 * stride
            for (k, node) in nodes.enumerated() {
                // The part this node follows, not the node's own index: see
                // `partOf`.
                let part = k < partOf.count ? partOf[k] : k
                guard part >= 0, part < partCount else { continue }
                let p = b0 + part * 7, q = b1 + part * 7
                node.position = SCNVector3(
                    x: mix(s[p], s[q], t),
                    y: mix(s[p + 1], s[q + 1], t),
                    z: mix(s[p + 2], s[q + 2], t))
                // stored (w, x, y, z); SceneKit wants (x, y, z, w)
                let orient = slerp(
                    (s[p + 3], s[p + 4], s[p + 5], s[p + 6]),
                    (s[q + 3], s[q + 4], s[q + 5], s[q + 6]), t)
                node.orientation = SCNVector4(orient.1, orient.2, orient.3,
                                              orient.0)
                // No scale here, and that is deliberate: geom_size is the
                // mesh's bounding box half-extent, not a scale factor (the
                // thorax reports [0.0439, 0.0584, 0.0601] against a mesh of
                // 0.088 x 0.105 x 0.116 — the same numbers, halved), and
                // `fly.bin` is packed from the compiled model at life size.
                // Multiplying by it draws the animal at 4–9 % of itself;
                // see docs/AUDIT.md §0 for the projection that proves it.
            }
        }
    }

    /// Pose the animal from the live solver.
    ///
    /// One node per visual geom, keyed by name — the mesh packer and the body
    /// asset both come from the same MJCF geoms, so the names are the same
    /// strings, and a name that is missing is a mesh that has no physics to
    /// follow rather than a silent wrong pose on the wrong body.
    func apply(live: FlyLiveBody) {
        guard !nodes.isEmpty else { return }
        let (positions, rotations) = live.visualWorld()
        if liveIndex == nil {
            var byName: [String: Int] = [:]
            for (i, name) in live.visualName.enumerated() { byName[name] = i }
            liveIndex = nodes.map { node in
                guard let name = node.name else { return -1 }
                return byName[name] ?? -1
            }
        }
        guard let map = liveIndex else { return }
        for (k, node) in nodes.enumerated() {
            let i = map[k]
            guard i >= 0, i < positions.count else { continue }
            let p = positions[i]
            node.position = SCNVector3(Float(p.x), Float(p.y), Float(p.z))
            // `quatFromMat` (FlyDynamics.swift) is the one conversion in the
            // app: it is the inverse of `quatToMat`, it is tested, and the
            // local copy this file used to carry returned the conjugate.
            let q = quatFromMat(rotations[i])
            node.orientation = SCNVector4(Float(q.x), Float(q.y), Float(q.z),
                                          Float(q.w))
            // Scale stays what node creation pinned it to (1): the solver
            // gives a pose, and the vertices are already life size.
        }
    }

    /// Where a named part is, in world coordinates — the same frame the odor
    /// field and the camera limits are written in. `head` is where the antennae
    /// are, and the antennae are what smell.
    /// Where the animal smells from: the antennae, which the body model does not
    /// name — it names the head they sit on. Which of the head's parts exists
    /// depends on the body file (flybody's fused model calls the visual head
    /// mesh `head_body`, the un-fused one `head`), so the names are tried in
    /// order and the one that was used is kept.
    static let odorParts = ["head", "head_body", "head_red"]

    /// The part the smell is sampled at, or nil if this body has no head in it.
    private(set) var odorPart: String?

    /// The point the odor field is read at. `WorldModel.sampleOdor` uses this
    /// rather than a name, so a build whose body file uses a different name for
    /// its head reports that it cannot smell instead of reading a silent zero —
    /// a zero that is exactly what clean air reads as.
    func odorSamplePosition() -> SIMD3<Double>? {
        for name in FlyWorld.odorParts {
            if let p = position(of: name) {
                odorPart = name
                return p
            }
        }
        odorPart = nil
        return nil
    }

    func position(of name: String) -> SIMD3<Double>? {
        guard let node = nodes.first(where: { $0.name == name }) else { return nil }
        let p = node.simdPosition
        return SIMD3<Double>(Double(p.x), Double(p.y), Double(p.z))
    }

    /// A disc on the floor where the odor comes from, so the smell is somewhere
    /// you can see rather than a number in a corner of the screen.
    /// Move the real banana dish and its odor plume origin in the world.
    /// Zero scripted eating — the fly only knows about it via real antennae
    /// odor sampling (`odorField`) and its compound eyes (`WorldEyeCapture`).
    func placeFood(at pos: SIMD3<Double>) {
        odorField.moveSource(to: pos)
        if let node = scene.rootNode.childNode(withName: "odor_source", recursively: true) {
            node.position = SCNVector3(Float(pos.x), Float(pos.y), floorZ)
        }
    }

    private static func markOdor(in scene: SCNScene, at source: SIMD3<Double>,
                                z: Float) {
        let group = SCNNode()
        group.name = "odor_source"
        group.position = SCNVector3(Float(source.x), Float(source.y), z)

        // Subtle odor halo ring on the floor
        let halo = SCNCylinder(radius: 0.068, height: 0.0008)
        let haloMat = SCNMaterial()
        haloMat.lightingModel = .constant
        haloMat.diffuse.contents = UIColor(red: 0.36, green: 0.62, blue: 0.38, alpha: 0.35)
        halo.materials = [haloMat]
        let haloNode = SCNNode(geometry: halo)
        haloNode.eulerAngles = SCNVector3(Float.pi / 2, 0, 0)
        haloNode.position = SCNVector3(0, 0, 0.0004)
        group.addChildNode(haloNode)

        // Tiny ceramic dish
        let dish = SCNCylinder(radius: 0.044, height: 0.010)
        let dishMat = SCNMaterial()
        dishMat.diffuse.contents = UIColor(red: 0.89, green: 0.87, blue: 0.81, alpha: 1)
        dishMat.roughness.contents = 0.4
        dish.materials = [dishMat]
        let dishNode = SCNNode(geometry: dish)
        dishNode.eulerAngles = SCNVector3(Float.pi / 2, 0, 0)
        dishNode.position = SCNVector3(0, 0, 0.005)
        group.addChildNode(dishNode)

        // Sliced banana bait centered on the odor source
        let banana = SCNCylinder(radius: 0.030, height: 0.014)
        let bananaMat = SCNMaterial()
        bananaMat.diffuse.contents = UIColor(red: 0.96, green: 0.90, blue: 0.56, alpha: 1)
        bananaMat.roughness.contents = 0.65
        banana.materials = [bananaMat]
        let bananaNode = SCNNode(geometry: banana)
        bananaNode.eulerAngles = SCNVector3(Float.pi / 2, 0, 0)
        bananaNode.position = SCNVector3(0, 0, 0.015)
        group.addChildNode(bananaNode)

        scene.rootNode.addChildNode(group)
    }

    /// Where the animal is, so a camera can keep it in frame.
    func centre() -> SCNVector3 {
        guard !nodes.isEmpty else { return SCNVector3(0, 0, floorZ) }
        var x: Float = 0, y: Float = 0, z: Float = 0, w: Float = 0
        for (k, node) in nodes.enumerated() {
            let weight = k < weightOf.count ? weightOf[k] : 1
            x += node.position.x * weight
            y += node.position.y * weight
            z += node.position.z * weight
            w += weight
        }
        guard w > 0 else { return SCNVector3(0, 0, floorZ) }
        return SCNVector3(x / w, y / w, z / w)
    }

    /// Frames in the recording, if one was packed. Zero means the screen is
    /// running the solver, which is the only way it runs now.
    var count: Int { frameCount }
    var hz: Int { frameHz }
    var hasRecording: Bool { frameCount > 0 && !framesData.isEmpty }
    var floor: Float { floorZ }
    /// Meshes actually drawn — the parts that carry geometry.
    var meshCount: Int { nodes.count }
    var faceCount: Int { manifest.body_geometry.n_face }
}

// MARK: - Small maths

/// The quaternion of a rotation matrix lives in FlyDynamics.swift beside
/// `quatToMat` — one implementation, tested where the tests can reach it — and
/// the interpolation below is what the (unused) recording path needs.

@inline(__always) private func mix(_ a: Float32, _ b: Float32,
                                   _ t: Float) -> Float {
    a + (b - a) * t
}

/// Spherical interpolation between two quaternions held as (w, x, y, z).
private func slerp(_ a: (Float, Float, Float, Float),
                   _ b: (Float, Float, Float, Float),
                   _ t: Float) -> (Float, Float, Float, Float) {
    var bx = b.1, by = b.2, bz = b.3, bw = b.0
    var dot = a.0 * bw + a.1 * bx + a.2 * by + a.3 * bz
    if dot < 0 {                       // take the short way round
        bx = -bx; by = -by; bz = -bz; bw = -bw
        dot = -dot
    }
    if dot > 0.9995 {
        let w = a.0 + (bw - a.0) * t, x = a.1 + (bx - a.1) * t
        let y = a.2 + (by - a.2) * t, z = a.3 + (bz - a.3) * t
        let n = sqrtf(w * w + x * x + y * y + z * z)
        return n > 0 ? (w / n, x / n, y / n, z / n) : (1, 0, 0, 0)
    }
    let theta = acos(min(max(dot, -1), 1))
    let sinTheta = sin(theta)
    guard sinTheta > 1e-6 else { return a }
    let wa = sin((1 - t) * theta) / sinTheta
    let wb = sin(t * theta) / sinTheta
    let w = a.0 * wa + bw * wb, x = a.1 * wa + bx * wb
    let y = a.2 * wa + by * wb, z = a.3 * wa + bz * wb
    let n = sqrtf(w * w + x * x + y * y + z * z)
    return n > 0 ? (w / n, x / n, y / n, z / n) : (1, 0, 0, 0)
}
