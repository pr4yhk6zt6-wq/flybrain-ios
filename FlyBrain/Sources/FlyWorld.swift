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
    /// Natural sunlit glass terrarium dimensions: spacious for walking and flight
    /// while keeping rich moss, stone, twig, and ripe-fruit landmarks in view.
    static let roomScale: Float = 3.2
    static let roomHalfW: Float = 1.00 * roomScale
    static let roomHalfD: Float = 1.00 * roomScale
    static let roomHeight: Float = 1.15 * roomScale
    private(set) var roomObstacles: [RoomObstacle] = []
    /// All ripe fruit stations in the terrarium (index 0 is the movable primary dish).
    private(set) var foodStations: [SIMD3<Double>] = []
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

        let built = FlyWorld.dress(scene: scene, floorZ: floorZ)
        self.roomObstacles = built.obstacles
        self.foodStations = [odorField.source] + built.extraFoods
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
    private static func dress(scene: SCNScene, floorZ: Float) -> (obstacles: [RoomObstacle], extraFoods: [SIMD3<Double>]) {
        // Subtle fine reference grid sitting just above the soil bed so scale reads clearly.
        let grid = FlyWorld.grid(extent: 0.6, step: 0.04, z: floorZ + 0.0025)
        if let mat = grid.geometry?.firstMaterial {
            mat.diffuse.contents = UIColor(red: 0.28, green: 0.36, blue: 0.24, alpha: 0.22)
        }
        scene.rootNode.addChildNode(grid)

        // Warm dappled sunlight coming through the terrarium's sunlit glass side
        let key = SCNNode()
        key.light = SCNLight()
        key.light?.type = .directional
        key.light?.intensity = 1450
        key.light?.color = UIColor(red: 1.0, green: 0.96, blue: 0.86, alpha: 1)
        key.position = SCNVector3(-0.9, -0.5, 1.4)
        scene.rootNode.addChildNode(key)

        // Soft sky bounce from opposite canopy side
        let fill = SCNNode()
        fill.light = SCNLight()
        fill.light?.type = .directional
        fill.light?.intensity = 420
        fill.light?.color = UIColor(red: 0.78, green: 0.90, blue: 0.86, alpha: 1)
        fill.position = SCNVector3(0.8, 0.7, 0.6)
        scene.rootNode.addChildNode(fill)

        // Gentle warm botanical ambient light
        let ambient = SCNNode()
        ambient.light = SCNLight()
        ambient.light?.type = .ambient
        ambient.light?.intensity = 420
        ambient.light?.color = UIColor(red: 0.96, green: 0.98, blue: 0.94, alpha: 1)
        scene.rootNode.addChildNode(ambient)

        // Sunlit warm greenhouse backdrop outside the glass walls
        scene.background.contents = UIColor(red: 0.91, green: 0.94, blue: 0.90, alpha: 1)
        return FlyWorld.dressTerrariumRim(in: scene, z: floorZ)
    }

    /// Natural sunlit botanical glass terrarium (`terrarium_v6`):
    /// soil & moss ground patches, river stones, branching climbing twigs/perches,
    /// layered moss mounds & fern foliage, dappled sunlight skylight, and multiple
    /// ripe fruit stations. Every solid shape is registered in `obstacles` so
    /// SceneKit rendering, collision, and pure-math compound-eye raycasting share
    /// a single source of truth.
    private static func dressTerrariumRim(in scene: SCNScene, z: Float) -> (obstacles: [RoomObstacle], extraFoods: [SIMD3<Double>]) {
        let terrarium = SCNNode()
        terrarium.name = "terrarium_v6"
        var obstacles: [RoomObstacle] = []
        var extraFoods: [SIMD3<Double>] = []

        let S: Float = FlyWorld.roomScale
        let W: Float = 2.00 * S
        let D: Float = 2.00 * S
        let H: Float = 1.15 * S
        let hx = W * 0.5
        let hy = D * 0.5

        func rgb(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat) -> SIMD3<UInt8> {
            SIMD3<UInt8>(UInt8(clamping: Int(r * 255)),
                         UInt8(clamping: Int(g * 255)),
                         UInt8(clamping: Int(b * 255)))
        }

        func mat(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1.0,
                 rough: CGFloat = 0.88, doubleSided: Bool = false) -> SCNMaterial {
            let m = SCNMaterial()
            m.diffuse.contents = UIColor(red: r, green: g, blue: b, alpha: a)
            m.roughness.contents = rough
            m.isDoubleSided = doubleSided
            return m
        }

        func addBox(_ x0: Float, _ y0: Float, _ z0: Float,
                    _ x1: Float, _ y1: Float, _ z1: Float,
                    _ m: SCNMaterial,
                    color: SIMD3<UInt8>,
                    chamfer: CGFloat = 0,
                    solid: Bool = true,
                    name: String = "") {
            let sx0 = x0 * S, sy0 = y0 * S, sz0 = z0 * S
            let sx1 = x1 * S, sy1 = y1 * S, sz1 = z1 * S
            let g = SCNBox(width: CGFloat(sx1 - sx0),
                           height: CGFloat(sy1 - sy0),
                           length: CGFloat(sz1 - sz0),
                           chamferRadius: chamfer * CGFloat(S))
            g.materials = [m]
            let n = SCNNode(geometry: g)
            n.name = name
            n.position = SCNVector3((sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5, z + (sz0 + sz1) * 0.5)
            terrarium.addChildNode(n)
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
            terrarium.addChildNode(n)
        }

        // Botanical palette
        let soilMat      = mat(0.29, 0.22, 0.16, 1.0, rough: 0.96)
        let soilWarmMat  = mat(0.36, 0.27, 0.19, 1.0, rough: 0.95)
        let mossDeepMat  = mat(0.22, 0.42, 0.20, 1.0, rough: 0.95)
        let mossBrightMat = mat(0.34, 0.55, 0.25, 1.0, rough: 0.94)
        let mossSageMat  = mat(0.41, 0.56, 0.33, 1.0, rough: 0.94)
        let stoneDarkMat = mat(0.42, 0.43, 0.41, 1.0, rough: 0.85)
        let stoneWarmMat = mat(0.57, 0.54, 0.48, 1.0, rough: 0.86)
        let barkDarkMat  = mat(0.37, 0.26, 0.18, 1.0, rough: 0.90)
        let barkWarmMat  = mat(0.48, 0.35, 0.24, 1.0, rough: 0.88)
        let fernDarkMat  = mat(0.19, 0.44, 0.22, 1.0, rough: 0.82)
        let fernLightMat = mat(0.31, 0.58, 0.27, 1.0, rough: 0.80)
        let frameWoodMat = mat(0.33, 0.24, 0.17, 1.0, rough: 0.72)
        let brassMat     = mat(0.76, 0.64, 0.38, 1.0, rough: 0.32)
        let glassMat     = mat(0.84, 0.94, 0.92, 0.16, rough: 0.08, doubleSided: false)
        let sunGlassMat  = mat(0.98, 0.96, 0.82, 0.30, rough: 0.10, doubleSided: false)
        sunGlassMat.emission.contents = UIColor(red: 1.0, green: 0.96, blue: 0.82, alpha: 0.28)
        let sunPatchMat  = mat(0.56, 0.68, 0.38, 0.26, rough: 0.95)
        sunPatchMat.lightingModel = .constant

        // Soil substrate floor & subtle sunlit glass enclosure (inward-facing one-way panes)
        addWall(w: W, h: D, pos: SCNVector3(0, 0, z - 0.004), euler: SCNVector3(0, 0, 0), m: soilMat, name: "terrarium_floor")
        addWall(w: W, h: D, pos: SCNVector3(0, 0, z + H), euler: SCNVector3(Float.pi, 0, 0), m: sunGlassMat, name: "terrarium_skylight")

        addWall(w: W, h: H, pos: SCNVector3(0, hy, z + H * 0.5), euler: SCNVector3(Float.pi / 2, 0, 0), m: glassMat, name: "glass_back")
        addWall(w: W, h: H, pos: SCNVector3(0, -hy, z + H * 0.5), euler: SCNVector3(-Float.pi / 2, 0, 0), m: glassMat, name: "glass_front")
        addWall(w: D, h: H, pos: SCNVector3(-hx, 0, z + H * 0.5), euler: SCNVector3(0, Float.pi / 2, 0), m: sunGlassMat, name: "glass_left_sun")
        addWall(w: D, h: H, pos: SCNVector3(hx, 0, z + H * 0.5), euler: SCNVector3(0, -Float.pi / 2, 0), m: glassMat, name: "glass_right")

        // Subtle wooden tray rim & brass corner posts (frames the terrarium beautifully)
        let rimH: Float = 0.055
        let rimT: Float = 0.024
        addBox(-1.0, 1.0 - rimT, 0.0, 1.0, 1.0, rimH, frameWoodMat, color: rgb(0.33, 0.24, 0.17), solid: false, name: "rim_back")
        addBox(-1.0, -1.0, 0.0, 1.0, -1.0 + rimT, rimH, frameWoodMat, color: rgb(0.33, 0.24, 0.17), solid: false, name: "rim_front")
        addBox(-1.0, -1.0 + rimT, 0.0, -1.0 + rimT, 1.0 - rimT, rimH, frameWoodMat, color: rgb(0.33, 0.24, 0.17), solid: false, name: "rim_left")
        addBox(1.0 - rimT, -1.0 + rimT, 0.0, 1.0, 1.0 - rimT, rimH, frameWoodMat, color: rgb(0.33, 0.24, 0.17), solid: false, name: "rim_right")

        let postT: Float = 0.018
        for (px, py, nm) in [
            (-1.0, -1.0, "post_fl"), (1.0 - postT, -1.0, "post_fr"),
            (-1.0, 1.0 - postT, "post_bl"), (1.0 - postT, 1.0 - postT, "post_br")
        ] {
            addBox(px, py, rimH, px + postT, py + postT, 1.15, brassMat, color: rgb(0.76, 0.64, 0.38), solid: false, name: nm)
        }
        // Top rim frame
        addBox(-1.0, 1.0 - postT, 1.13, 1.0, 1.0, 1.15, brassMat, color: rgb(0.76, 0.64, 0.38), solid: false, name: "top_back")
        addBox(-1.0, -1.0, 1.13, 1.0, -1.0 + postT, 1.15, brassMat, color: rgb(0.76, 0.64, 0.38), solid: false, name: "top_front")
        addBox(-1.0, -1.0, 1.13, -1.0 + postT, 1.0, 1.15, brassMat, color: rgb(0.76, 0.64, 0.38), solid: false, name: "top_left")
        addBox(1.0 - postT, -1.0, 1.13, 1.0, 1.0, 1.15, brassMat, color: rgb(0.76, 0.64, 0.38), solid: false, name: "top_right")

        // Organic soil & moss carpet patches (very thin so the fly walks cleanly over them)
        addBox(-0.92, -0.88, 0.0001, 0.25, 0.35, 0.0004, mossDeepMat, color: rgb(0.22, 0.42, 0.20), solid: false, name: "moss_carpet_sw")
        addBox(-0.35, 0.15, 0.0001, 0.88, 0.90, 0.0004, mossBrightMat, color: rgb(0.34, 0.55, 0.25), solid: false, name: "moss_carpet_ne")
        addBox(0.20, -0.86, 0.0001, 0.86, -0.05, 0.0004, soilWarmMat, color: rgb(0.36, 0.27, 0.19), solid: false, name: "soil_patch_se")
        addBox(-0.78, 0.28, 0.0001, -0.10, 0.86, 0.0004, mossSageMat, color: rgb(0.41, 0.56, 0.33), solid: false, name: "moss_carpet_nw")
        addBox(-0.18, -0.26, 0.0002, 0.42, 0.18, 0.0005, mossBrightMat, color: rgb(0.34, 0.55, 0.25), solid: false, name: "moss_spawn_ring")

        // Dappled sunlight pools cast across the terrarium floor
        addBox(-0.68, -0.35, 0.0006, -0.15, 0.25, 0.0008, sunPatchMat, color: rgb(0.56, 0.68, 0.38), solid: false, name: "sun_pool_1")
        addBox(0.08, -0.05, 0.0006, 0.52, 0.46, 0.0008, sunPatchMat, color: rgb(0.56, 0.68, 0.38), solid: false, name: "sun_pool_2")

        // River stones & pebbles (solid, rounded with chamfer, perchable)
        addBox(-0.68, 0.38, 0.001, -0.32, 0.72, 0.145, stoneDarkMat, color: rgb(0.42, 0.43, 0.41), chamfer: 0.045, solid: true, name: "stone_boulder_nw")
        addBox(-0.42, 0.56, 0.001, -0.16, 0.78, 0.088, stoneWarmMat, color: rgb(0.57, 0.54, 0.48), chamfer: 0.030, solid: true, name: "stone_flat_nw")
        addBox(0.48, -0.66, 0.001, 0.80, -0.34, 0.120, stoneWarmMat, color: rgb(0.57, 0.54, 0.48), chamfer: 0.038, solid: true, name: "stone_river_se")
        addBox(0.34, -0.78, 0.001, 0.52, -0.58, 0.062, stoneDarkMat, color: rgb(0.42, 0.43, 0.41), chamfer: 0.022, solid: true, name: "pebble_se")
        addBox(-0.66, -0.58, 0.001, -0.46, -0.40, 0.072, stoneWarmMat, color: rgb(0.57, 0.54, 0.48), chamfer: 0.024, solid: true, name: "pebble_sw")
        addBox(0.62, 0.18, 0.001, 0.82, 0.38, 0.092, stoneDarkMat, color: rgb(0.42, 0.43, 0.41), chamfer: 0.028, solid: true, name: "pebble_e")

        // Moss mounds (soft raised cushions around stones)
        addBox(-0.84, 0.16, 0.001, -0.52, 0.46, 0.082, mossBrightMat, color: rgb(0.34, 0.55, 0.25), chamfer: 0.032, solid: true, name: "moss_mound_w")
        addBox(0.36, 0.44, 0.001, 0.82, 0.84, 0.115, mossDeepMat, color: rgb(0.22, 0.42, 0.20), chamfer: 0.042, solid: true, name: "moss_mound_ne")

        // Climbing driftwood & branching twigs (elevated perches the fly can land on)
        addBox(-0.76, -0.18, 0.002, -0.58, -0.02, 0.38, barkDarkMat, color: rgb(0.37, 0.26, 0.18), chamfer: 0.025, solid: true, name: "twig_trunk_w")
        addBox(-0.64, -0.14, 0.22, -0.18, -0.04, 0.29, barkWarmMat, color: rgb(0.48, 0.35, 0.24), chamfer: 0.022, solid: true, name: "twig_perch_mid")
        addBox(-0.62, -0.06, 0.34, -0.26, 0.18, 0.40, barkWarmMat, color: rgb(0.48, 0.35, 0.24), chamfer: 0.020, solid: true, name: "twig_branch_upper")

        // Second low fallen branch on the east side
        addBox(0.18, 0.52, 0.002, 0.72, 0.62, 0.075, barkDarkMat, color: rgb(0.37, 0.26, 0.18), chamfer: 0.022, solid: true, name: "driftwood_log_ne")

        // Fern / botanical foliage clusters (high visual contrast for compound eyes)
        addBox(0.56, 0.54, 0.11, 0.88, 0.86, 0.28, fernDarkMat, color: rgb(0.19, 0.44, 0.22), chamfer: 0.035, solid: true, name: "fern_base_ne")
        addBox(0.62, 0.60, 0.28, 0.84, 0.82, 0.44, fernLightMat, color: rgb(0.31, 0.58, 0.27), chamfer: 0.030, solid: true, name: "fern_crown_ne")
        addBox(-0.88, -0.82, 0.002, -0.60, -0.54, 0.19, fernDarkMat, color: rgb(0.19, 0.44, 0.22), chamfer: 0.030, solid: true, name: "fern_base_sw")
        addBox(-0.82, -0.76, 0.19, -0.66, -0.60, 0.31, fernLightMat, color: rgb(0.31, 0.58, 0.27), chamfer: 0.025, solid: true, name: "fern_crown_sw")

        // Ripe fruit stations (extra odor + high-contrast visual foraging targets)
        func addFruitStation(x: Float, y: Float, zOff: Float,
                             radius: CGFloat, color: UIColor,
                             name: String) {
            let fruitPos = SCNVector3(x * S, y * S, z + zOff * S + Float(radius))
            let leafPad = SCNCylinder(radius: radius * 1.65, height: 0.004)
            let padMat = mat(0.28, 0.49, 0.23, 0.95, rough: 0.90)
            leafPad.materials = [padMat]
            let padNode = SCNNode(geometry: leafPad)
            padNode.eulerAngles = SCNVector3(Float.pi / 2, 0, 0)
            padNode.position = SCNVector3(fruitPos.x, fruitPos.y, z + zOff * S + 0.003)
            terrarium.addChildNode(padNode)

            let body = SCNSphere(radius: radius)
            let fMat = SCNMaterial()
            fMat.diffuse.contents = color
            fMat.roughness.contents = 0.42
            body.materials = [fMat]
            let fNode = SCNNode(geometry: body)
            fNode.name = name
            fNode.position = fruitPos
            terrarium.addChildNode(fNode)

            extraFoods.append(SIMD3<Double>(Double(fruitPos.x), Double(fruitPos.y), Double(fruitPos.z)))
        }

        // 1) Ripe berry cluster on mossy patch (front-right)
        addFruitStation(x: 0.28, y: -0.36, zOff: 0.0, radius: 0.055,
                        color: UIColor(red: 0.78, green: 0.16, blue: 0.28, alpha: 1.0),
                        name: "fruit_berry")
        // 2) Ripe peach/apple chunk near the sunlit twig (west-north)
        addFruitStation(x: -0.26, y: 0.28, zOff: 0.0, radius: 0.068,
                        color: UIColor(red: 0.94, green: 0.48, blue: 0.22, alpha: 1.0),
                        name: "fruit_peach")
        // 3) Golden mango wedge on the east floor near the driftwood
        addFruitStation(x: 0.42, y: 0.16, zOff: 0.0, radius: 0.062,
                        color: UIColor(red: 0.96, green: 0.78, blue: 0.20, alpha: 1.0),
                        name: "fruit_mango")

        // Keep terrarium visible to the fly's compound eyes
        terrarium.enumerateChildNodes { node, _ in
            node.categoryBitMask = 0x2
        }
        scene.rootNode.addChildNode(terrarium)
        return (obstacles, extraFoods)
    }

    /// Physical AABB collision against terrarium glass walls, skylight, stones,
    /// twigs, and foliage. Pushes `pos` cleanly outside any intersecting box and
    /// outputs the outward surface `normal` so the body slides smoothly instead
    /// of executing a scripted yaw spin.
    func resolveCollision(pos: inout SIMD3<Double>, radius: Double, normal: inout SIMD3<Double>) -> Bool {
        var hit = false
        normal = .zero
        let maxX = Double(FlyWorld.roomHalfW) - radius
        let maxY = Double(FlyWorld.roomHalfD) - radius
        let maxZ = Double(floorZ + FlyWorld.roomHeight) - radius
        if pos.x > maxX { pos.x = maxX; normal += SIMD3(-1, 0, 0); hit = true }
        if pos.x < -maxX { pos.x = -maxX; normal += SIMD3(1, 0, 0); hit = true }
        if pos.y > maxY { pos.y = maxY; normal += SIMD3(0, -1, 0); hit = true }
        if pos.y < -maxY { pos.y = -maxY; normal += SIMD3(0, 1, 0); hit = true }
        if pos.z > maxZ { pos.z = maxZ; normal += SIMD3(0, 0, -1); hit = true }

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
            if m == dz1 { pos.z = maxZ; normal += SIMD3(0, 0, 1) }
            else if m == dx0 { pos.x = minX; normal += SIMD3(-1, 0, 0) }
            else if m == dx1 { pos.x = maxX; normal += SIMD3(1, 0, 0) }
            else if m == dy0 { pos.y = minY; normal += SIMD3(0, -1, 0) }
            else if m == dy1 { pos.y = maxY; normal += SIMD3(0, 1, 0) }
            else { pos.z = minZ; normal += SIMD3(0, 0, -1) }
            hit = true
        }
        let nLen = (normal.x * normal.x + normal.y * normal.y + normal.z * normal.z).squareRoot()
        if nLen > 1e-6 { normal /= nLen }
        return hit
    }

    func resolveCollision(pos: inout SIMD3<Double>, radius: Double) -> Bool {
        var n = SIMD3<Double>.zero
        return resolveCollision(pos: &pos, radius: radius, normal: &n)
    }

    /// Evaluates the strongest odor concentration & drive across all ripe fruit
    /// stations in the terrarium (index 0 uses the primary `odorField` directly).
    func sampleAllFruitsOdor(at point: SIMD3<Double>, tMs: Double) -> (concentration: Double, drive: Double) {
        var bestC = odorField.concentration(at: point, tMs: tMs)
        var bestD = odorField.drive(at: point, tMs: tMs)
        if foodStations.count > 1 {
            var tempField = odorField
            for i in 1..<foodStations.count {
                tempField.moveSource(to: foodStations[i])
                let c = tempField.concentration(at: point, tMs: tMs)
                if c > bestC {
                    bestC = c
                    bestD = tempField.drive(at: point, tMs: tMs)
                }
            }
        }
        return (bestC, bestD)
    }

    /// Pure-math raycast against the exact same terrarium bounds, stones, twigs,
    /// moss mounds, fern tufts, and ripe fruit stations shown in SceneKit.
    func raycastRoom(origin o: SIMD3<Float>,
                     dir d: SIMD3<Float>,
                     maxDist: Float = 16.0,
                     foodPos: SIMD3<Float>? = nil,
                     loomPos: SIMD3<Float>? = nil) -> (r: UInt8, g: UInt8, b: UInt8, dist: Float) {
        var bestT = maxDist
        var cr: UInt8 = 228, cg: UInt8 = 238, cb: UInt8 = 224
        let invX: Float = abs(d.x) > 1e-6 ? 1.0 / d.x : 1e9
        let invY: Float = abs(d.y) > 1e-6 ? 1.0 / d.y : 1e9
        let invZ: Float = abs(d.z) > 1e-6 ? 1.0 / d.z : 1e9

        // Soil floor / sunlit skylight / 4 glass walls (brighter on the -X sunlit side)
        if d.z < -1e-6 {
            let t = (floorZ - o.z) / d.z
            if t > 0.01 && t < bestT {
                bestT = t; cr = 74; cg = 56; cb = 41 // rich soil
            }
        } else if d.z > 1e-6 {
            let t = (floorZ + FlyWorld.roomHeight - o.z) / d.z
            if t > 0.01 && t < bestT {
                bestT = t; cr = 248; cg = 245; cb = 222 // warm skylight
            }
        }
        if d.y > 1e-6 {
            let t = (FlyWorld.roomHalfD - o.y) / d.y
            if t > 0.01 && t < bestT {
                bestT = t; cr = 204; cg = 224; cb = 210 // garden glass
            }
        } else if d.y < -1e-6 {
            let t = (-FlyWorld.roomHalfD - o.y) / d.y
            if t > 0.01 && t < bestT {
                bestT = t; cr = 210; cg = 226; cb = 216
            }
        }
        if d.x < -1e-6 {
            let t = (-FlyWorld.roomHalfW - o.x) / d.x
            if t > 0.01 && t < bestT {
                bestT = t; cr = 250; cg = 244; cb = 206 // bright sunlit glass (-X)
            }
        } else if d.x > 1e-6 {
            let t = (FlyWorld.roomHalfW - o.x) / d.x
            if t > 0.01 && t < bestT {
                bestT = t; cr = 198; cg = 216; cb = 202 // shaded glass (+X)
            }
        }

        // Exact terrarium obstacle AABBs (stones, twigs, moss mounds, ferns, frame)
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

        // All ripe fruit stations (distinct high-contrast colours for compound eyes)
        let fruitColors: [(UInt8, UInt8, UInt8)] = [
            (245, 224, 112), // primary banana
            (204, 44, 72),   // berry
            (240, 124, 58),  // peach
            (246, 198, 52),  // mango
        ]
        for (idx, fs) in foodStations.enumerated() {
            let fp = (idx == 0 && foodPos != nil)
                ? foodPos!
                : SIMD3<Float>(Float(fs.x), Float(fs.y), Float(fs.z))
            let oc = o - fp
            let b = oc.x * d.x + oc.y * d.y + oc.z * d.z
            let rad: Float = idx == 0 ? 0.068 : 0.070
            let c = oc.x * oc.x + oc.y * oc.y + oc.z * oc.z - rad * rad
            let disc = b * b - c
            if disc > 0 {
                let t = -b - disc.squareRoot()
                if t > 0.01 && t < bestT {
                    bestT = t
                    let fc = fruitColors[idx % fruitColors.count]
                    cr = fc.0; cg = fc.1; cb = fc.2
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

        // Atmospheric depth shading for crisp depth perception in both eye panes
        let shade = max(0.38, min(1.0, 1.0 - (bestT / (maxDist * 1.15)) * 0.50))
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
        if !foodStations.isEmpty {
            foodStations[0] = pos
        } else {
            foodStations = [pos]
        }
        if let node = scene.rootNode.childNode(withName: "odor_source", recursively: true) {
            node.position = SCNVector3(Float(pos.x), Float(pos.y), floorZ + 0.004)
        }
    }

    private static func markOdor(in scene: SCNScene, at source: SIMD3<Double>,
                                z: Float) {
        let group = SCNNode()
        group.name = "odor_source"
        group.position = SCNVector3(Float(source.x), Float(source.y), z + 0.004)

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
