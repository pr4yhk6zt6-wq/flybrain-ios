//
//  WorldView.swift
//  The 3-D world: the animal, and two floating views of it you can drag.
//
//  Reachable from the "Map" button at the top right of the brain view.
//
//  The main view is the animal, which you can orbit and pinch. The two
//  floating panes are cameras on the animal's own left and right, looking
//  back at it, in the same scene — so what you see in them is not a second
//  simulation, it is the same animal from somewhere else. Drag either pane
//  anywhere on screen.
//
//  There is no gait here, no schedule and no clock in the controller. The
//  screen advances `FlyLiveBody` — the solver in FlyDynamics, on this device,
//  with the floor under it and gravity through it — and poses the meshes from
//  the state that produces. Nothing here is a recording and nothing here
//  decides a step: the posture comes from the animal's own muscle tone, and
//  the behaviour, when it comes, will come from the nerve cord through
//  `FlyLiveBody.drive`.
//

import SwiftUI
import SceneKit
import QuartzCore
import Metal
import UIKit

// MARK: - The three cameras

/// A rig that follows the animal, carrying one camera you steer and two
/// that watch its flanks.
/// A closed interval of tilt angles, with the clamp that goes with it.
///
/// Named rather than a tuple so the clamp is one implementation: the gesture
/// and the renderer both ask the same question — "how far down may the lens
/// go, here?" — and both have to answer it the same way or the drag springs
/// back when the finger lifts.
struct AngleBand: Equatable {
    let lower: Double
    let upper: Double

    init(_ lower: Double, _ upper: Double) {
        self.lower = min(lower, upper)
        self.upper = max(lower, upper)
    }

    func clamp(_ value: Double) -> Double {
        min(upper, max(lower, value))
    }

    /// How much tilt the floor leaves. Zero means the lens may only look
    /// horizontally; the badge the HUD prints is the lower end.
    var width: Double { upper - lower }

    /// How far the interval reaches below horizontal, in degrees — the number
    /// the HUD prints, so a screenshot says whether the floor is holding the
    /// camera up.
    var belowHorizonDeg: Double { min(0, lower) * 180 / .pi }
}

final class WorldRig {
    let root = SCNNode()            // moved to the animal's centre
    let focus = SCNNode()           // sits at the rig origin, which
                                    // is where the animal is
    let main = SCNNode()
    let left = SCNNode()
    let right = SCNNode()

    /// Which way is up, in a world where the fly walks on the xy plane and
    /// z is the sky. SceneKit's look-at assumes y is up, so the orientation
    /// is worked out here instead.
    private static let up = (Float(0), Float(0), Float(1))

    init(mainFov: Double = 38, paneFov: Double = 50,
         paneDistance: Double = 0.306) {
        root.name = "rig"
        root.addChildNode(focus)

        // The fly faces +x; its left is +y and its right is −y. The two
        // flanking cameras sit a body length out and a little above, so the
        // whole animal fits the little pane — and how far out that is comes
        // from the asset (`tools/measure_view.py`), because the distance at
        // which the animal fits is a property of the animal and the lens and
        // not of this file. The panes are the one view in IMG_2715 that showed
        // a fly standing correctly assembled: they are the measurement that
        // says the pose and the meshes are fine and the main camera is not.
        camera(main, CGFloat(mainFov), SCNVector3(0.40, -0.30, 0.25))
        // Both eye panes are TRUE first-person compound-eye cameras looking OUTWARD
        // from the fly's head (forward-left and forward-right), never back at its own face.
        setupEyeCamera(left, fov: 92)
        setupEyeCamera(right, fov: 92)
        updateEyeCameras(bodyRot: .identity)
    }

    private func setupEyeCamera(_ n: SCNNode, fov: CGFloat) {
        let c = SCNCamera()
        c.fieldOfView = fov
        c.zNear = 0.015          // starts just outside the compound eye surface
        c.zFar = 35.0
        n.camera = c
        root.addChildNode(n)
    }

    /// Position and orient both compound-eye cameras outward in the fly's head frame.
    /// Local fly frame: +x = forward, +y = left, +z = up.
    func updateEyeCameras(bodyRot: Mat3) {
        let yawRad = 52.0 * Double.pi / 180.0
        let pitchZ = -0.08
        let eyes: [(SCNNode, Double)] = [(left, 1.0), (right, -1.0)]
        for (node, side) in eyes {
            let localPos = Vec3(0.145, side * 0.062, 0.042)
            let wp = bodyRot * localPos
            node.position = SCNVector3(Float(wp.x), Float(wp.y), Float(wp.z))

            // Outward viewing direction (camera -z points along `forward`)
            let localFwd = Vec3(cos(yawRad), side * sin(yawRad), pitchZ)
            let fwd = bodyRot * localFwd
            let fl = max(1e-9, fwd.length)
            let f = fwd * (1.0 / fl)
            let zAxis = f * -1.0
            let worldUp = Vec3(0, 0, 1)
            var xAxis = cross(worldUp, zAxis)
            if xAxis.length < 1e-6 {
                xAxis = bodyRot * Vec3(0, 1, 0)
            } else {
                xAxis = xAxis * (1.0 / xAxis.length)
            }
            let yAxis = cross(zAxis, xAxis)
            let q = quatFromMat(Mat3(columns: (xAxis, yAxis, zAxis)))
            node.orientation = SCNVector4(Float(q.x), Float(q.y), Float(q.z), Float(q.w))
        }
    }

    private func camera(_ n: SCNNode, _ fov: CGFloat, _ at: SCNVector3) {
        let c = SCNCamera()
        c.fieldOfView = fov
        c.zNear = 0.015          // crisp depth precision; avoids z-fighting
        c.zFar = 35.0             // default far plane is a hundred metres
        n.camera = c
        n.position = at
        root.addChildNode(n)
        aim(n)
    }

    /// Point a camera back at the animal. Its −z axis is the way it looks.
    private func aim(_ n: SCNNode) {
        let p = (n.position.x, n.position.y, n.position.z)
        let len = sqrtf(p.0 * p.0 + p.1 * p.1 + p.2 * p.2)
        guard len > 1e-6 else { return }
        let z = (p.0 / len, p.1 / len, p.2 / len)        // away from target
        var x = (WorldRig.up.1 * z.2 - WorldRig.up.2 * z.1,
                 WorldRig.up.2 * z.0 - WorldRig.up.0 * z.2,
                 WorldRig.up.0 * z.1 - WorldRig.up.1 * z.0)
        var xl = sqrtf(x.0 * x.0 + x.1 * x.1 + x.2 * x.2)
        if xl < 1e-5 {                                   // looking down the
            x = (1, 0, 0)                                // up axis: pick one
            xl = 1
        }
        x = (x.0 / xl, x.1 / xl, x.2 / xl)
        let y = (z.1 * x.2 - z.2 * x.1,
                 z.2 * x.0 - z.0 * x.2,
                 z.0 * x.1 - z.1 * x.0)
        n.orientation = WorldRig.quaternion(x: x, y: y, z: z)
    }

    /// The rotation of a node whose local axes are `x`, `y`, `z` — the
    /// columns of its rotation matrix — as SceneKit's orientation.
    ///
    /// The conversion lives in `FlyDynamics.swift` (`quatFromMat`), beside the
    /// `quatToMat` it inverts, because it is testable there and because there
    /// used to be two copies: this one, and one in `FlyWorld.swift` that
    /// returned the conjugate and drew the animal in pieces
    /// (uploads/IMG_2713.png). One implementation, one test.
    private static func quaternion(
        x: (Float, Float, Float),
        y: (Float, Float, Float),
        z: (Float, Float, Float)) -> SCNVector4 {
        let m = Mat3(columns: (Vec3(Double(x.0), Double(x.1), Double(x.2)),
                               Vec3(Double(y.0), Double(y.1), Double(y.2)),
                               Vec3(Double(z.0), Double(z.1), Double(z.2))))
        let q = quatFromMat(m)
        return SCNVector4(Float(q.x), Float(q.y), Float(q.z), Float(q.w))
    }

    /// Where the camera you steer sits, in spherical coordinates about the
    /// animal — and the two rules that keep it a camera rather than a view from
    /// inside the floor.
    func set(azimuth: Double, elevation: Double, distance: Double,
             min minDistance: Double, max maxDistance: Double,
             floorZ: Double = -Double.greatestFiniteMagnitude,
             targetZ: Double = 0) {
        let d = max(minDistance, min(maxDistance, distance))
        let band = WorldRig.elevationBand(floorZ: floorZ, targetZ: targetZ,
                                          distance: d,
                                          margin: WorldRig.eyeMarginCM)
        let el = max(band.lower, min(band.upper, elevation))
        main.position = SCNVector3(
            Float(d * cos(el) * cos(azimuth)),
            Float(d * cos(el) * sin(azimuth)),
            Float(d * sin(el)))
        orient(main, azimuth: azimuth)
    }

    /// How far above the floor the lens has to stay, in cm. The floor is a
    /// plane the app dresses the scene with (`FlyWorld.dress`), and from below
    /// it is drawn *unlit* — the same floor reads bright from above and grey
    /// from underneath, which is exactly the "sometimes grey, sometimes white"
    /// in uploads/IMG_2715.png. Half a millimetre: less than the animal's
    /// smallest part, more than the depth precision at these ranges.
    static let eyeMarginCM = 0.05

    /// The tilt band the lens may hold at `distance`, given the floor and the
    /// point it orbits.
    ///
    /// Below the floor there is no animal to look at: the lens would be under a
    /// plane whose underside the scene does not light, so the view greys out
    /// and the grid floats in the sky. The old code clamped the tilt to ±83°
    /// and let the *distance* take the camera wherever it liked — at 0.82 cm
    /// with a 17° downward tilt the eye is already 0.19 cm below the floor
    /// plane, which is what IMG_2715 caught. So the limit is computed, not
    /// written down: `sin(el) >= (floor + margin - target) / distance`.
    static func elevationBand(floorZ: Double, targetZ: Double, distance: Double,
                              margin: Double) -> AngleBand {
        // Straight up is always allowed; straight down only as far as the
        // floor permits.
        let upper = 1.45
        guard distance > 1e-9 else { return AngleBand(-0.0, upper) }
        let s = (floorZ + margin - targetZ) / distance
        if s >= 1 { return AngleBand(upper, upper) }   // the floor is above the lens
        if s <= -1 { return AngleBand(-upper, upper) } // no floor within reach
        return AngleBand(asin(s), upper)
    }

    /// Point the camera from the two angles the user steers, not from its
    /// position vector.
    ///
    /// `aim` below works out the basis from `up × z`, which is undefined when
    /// the lens looks straight down — and the old code's fallback for that case
    /// was the world +x axis, so the image *rolled* in a step as the tilt
    /// crossed it. The basis belongs to the orbit, not to the vector: the
    /// camera's right is the orbit's tangent, which is defined at every tilt
    /// including the poles.
    private func orient(_ n: SCNNode, azimuth: Double) {
        let d = n.position
        let len = sqrt(Double(d.x * d.x + d.y * d.y + d.z * d.z))
        guard len > 1e-9 else { return }
        let z = (Double(d.x) / len, Double(d.y) / len, Double(d.z) / len)
        var x = (-sin(azimuth), cos(azimuth), 0.0)
        // (az, el) comes back as exactly the position it was built from, so
        // this is orthogonal by construction; the guard is for a caller that
        // hands in a position instead.
        let dot = x.0 * z.0 + x.1 * z.1 + x.2 * z.2
        x = (x.0 - dot * z.0, x.1 - dot * z.1, x.2 - dot * z.2)
        let xl = sqrt(x.0 * x.0 + x.1 * x.1 + x.2 * x.2)
        guard xl > 1e-9 else { aim(n); return }
        x = (x.0 / xl, x.1 / xl, x.2 / xl)
        let y = (z.1 * x.2 - z.2 * x.1,
                 z.2 * x.0 - z.0 * x.2,
                 z.0 * x.1 - z.1 * x.0)
        n.orientation = WorldRig.quaternion(x: (Float(x.0), Float(x.1), Float(x.2)),
                                             y: (Float(y.0), Float(y.1), Float(y.2)),
                                             z: (Float(z.0), Float(z.1), Float(z.2)))
    }
}

// MARK: - Playback

/// Owns the world and the clock that advances the animal in it.
///
/// Main-actor, because that is what it is: a `CADisplayLink` ticks it on the
/// main thread, it publishes to SwiftUI, and since step 6 it also talks to
/// `BrainEngine`, which is itself main-actor. The compiler is right to insist;
/// an actor-agnostic `WorldModel` would have been a claim that it is used off
/// the main thread, which it is not.
enum ControlMode: String {
    case fullPhysics = "100%"
    case dnOctopus = "DN"
}

/// Which locomotion behaviour the pose-tuning sheet forces, if any.
/// `Auto` keeps the brain-driven state machine; the rest pin the animal into
/// one behaviour so a pose can be inspected (and tuned) in isolation on a
/// real device. Debug-only; never touched by CI beyond compiling.
enum PosePreviewMode: String, CaseIterable {
    case auto = "Auto"
    case forceWalk = "Walk"
    case forceIdle = "Idle"
    case forceGroom = "Groom"
    case forceFly = "Fly"
}

@MainActor
final class WorldModel: ObservableObject {
    /// Running, or paused mid-stance.
    @Published var running: Bool = true
    /// Bumped at 10 Hz so the HUD re-reads the solver's own counters without
    /// rebuilding itself sixty times a second.
    @Published private(set) var pulses: Int = 0

    @Published var azimuth: Double = WorldModel.homeAzimuth
    @Published var elevation: Double = WorldModel.homeElevation
    /// Where the camera starts, and how far it may go either way. All three
    /// come from the world asset (`FlyWorld.ViewLimits`, measured by
    /// `tools/measure_view.py`) and are assigned in `init`; the value here is
    /// only what the property is worth before that.
    @Published var distance: Double = 1.0
    private let limits: FlyWorld.ViewLimits
    /// Magnification while a pinch is in flight; committed into `distance`
    /// when the pinch ends. Not published: only the renderer reads it.
    var liveZoom: Double = 1.0

    // MARK: - The camera

    /// Which way round the camera starts looking, and how high, and where the
    /// reset button puts it back. The *distance* is not here: it is the
    /// asset's own measurement (`limits.home`), because it is the only one of
    /// the three that depends on how big the animal is.
    static let homeAzimuth   = 2.2
    static let homeElevation = 0.42

    /// Radians of orbit per point of drag, and the same for tilt.
    ///
    /// These used to be applied to `DragGesture.translation` **as a total** on
    /// every `onChanged` event, which is the bug `IMG_2714` reported as "the
    /// camera spins and will not be controlled": a drag delivers many events,
    /// and adding the whole translation again each time makes the rotation grow
    /// as the *square* of the event count — a 200-point drag over 100 events
    /// moved the camera by roughly 0.008 × 200 × 50 = 80 radians. `orbit(dx:dy:)`
    /// takes deltas; `WorldScreen` measures them against the previous event.
    /// At 0.0035 rad/pt a full-width drag on a phone is 1.2 rad — a third of a
    /// turn, which is what a hand expects.
    static let orbitRate = 0.0035
    static let tiltRate  = 0.0025

    // `minDistance`/`maxDistance`/`homeDistance` used to live here as 0.22,
    // 3.0 and 1.0. IMG_2715 is the screenshot of what 0.22 did: a 38° lens at
    // 0.22 cm sees a window 0.70 mm wide, the animal's body is 1.24 mm across,
    // and 29.7% of the body's vertices were inside the frame — so the screen
    // showed a thorax filling it with legs and wings crossing at angles, which
    // reads as "the model is in pieces" when the model is fine. They are
    // measured from the animal now (`tools/measure_view.py`, into
    // `world.json`, checked by `tools/audit_view.py --gate`), and this screen
    // reads them out of the asset rather than carrying its own copy.

    /// One camera event, in points of drag **since the last event**.
    func orbit(dx: Double, dy: Double) {
        azimuth -= dx * WorldModel.orbitRate
        // Keep it in (−π, π] so a long spin cannot lose precision.
        if azimuth > .pi { azimuth -= 2 * .pi }
        if azimuth < -.pi { azimuth += 2 * .pi }
        elevation = tiltBand().clamp(elevation + dy * WorldModel.tiltRate)
    }

    /// The tilt band the floor allows at the current distance — computed here
    /// as well as used in `WorldRig.set`, because this is the property the
    /// gesture writes. A tilt that the renderer would silently clamp is a tilt
    /// that springs back when the finger lifts, which reads as a broken drag.
    func tiltBand() -> AngleBand {
        WorldRig.elevationBand(floorZ: Double(world.floor),
                               targetZ: Double(world.centre().z),
                               distance: max(0.01, distance),
                               margin: WorldRig.eyeMarginCM)
    }

    /// Pinch, in flight and committed.
    func zoom(by factor: Double) {
        guard factor > 0.01 else { return }
        distance = min(limits.max, max(limits.min, distance / factor))
        // Pulling in can put the floor inside the tilt the lens is already
        // holding: at the closest distance a downward tilt the animal allowed
        // would now be under the floor, so the tilt comes back with it.
        elevation = tiltBand().clamp(elevation)
    }

    /// Put the camera back where it starts. The reset button on this screen.
    func resetView() {
        azimuth = WorldModel.homeAzimuth
        elevation = WorldModel.homeElevation
        distance = limits.home
        liveZoom = 1.0
        elevation = tiltBand().clamp(elevation)
    }

    let world: FlyWorld
    /// The animal. Not a recording of one: see FlyLiveBody.
    let live: FlyLiveBody
    let rig: WorldRig

    /// The brain the animal's cord runs on, if the app has loaded one. The Map
    /// screen is not drawing while this screen is up, so this screen has to
    /// advance the connectome itself (BrainEngine.pump).
    private let engine: BrainEngine?
    /// The loop: organs out, pools back in (FlyCord.swift).
    private(set) var cord: FlyCord?
    @Published private(set) var cordLine = "the cord is not attached"
    /// The line under `cordLine`: the loudest pools by the rate the connectome
    /// reported, and how many connectome milliseconds those rates were
    /// averaged over. A rate measured over one millisecond is a different
    /// animal from one measured over a hundred, and the number is on screen so
    /// that a silent cord and a mis-measured one can be told apart.
    @Published private(set) var cordDetail = ""
    /// Simulated milliseconds of cord per wall second, measured — 1.0 is real
    /// time. Reported, never assumed.
    @Published private(set) var cordRealtime: Double = 0
    /// The smell at the antennae: the concentration the field puts there and
    /// the current it becomes, both reported rather than inferred. Zero is a
    /// real reading (clean air, or upwind of the source) — the HUD says which
    /// of the two, because a zero that could be a bug is a zero nobody trusts.
    @Published private(set) var odorConcentration: Double = 0
    @Published private(set) var odorDrive: Double = 0
    /// Set when the connectome has no olfactory group: the world still has a
    /// smell, but this build has no antenna to receive it.
    @Published private(set) var odorNote = ""
    /// Live status proving the brain is fed by the 3D world eye cameras.
    @Published private(set) var eyeVisionLine = "eyes: waiting for world frame"
    private var eyeCapture: WorldEyeCapture?
    private var loomingNode: SCNNode?
    private var loomingStart: CFTimeInterval = 0
    private var loomingOrigin = SIMD3<Double>.zero
    private var loomingTarget = SIMD3<Double>.zero
    private let loomingDuration: CFTimeInterval = 0.45
    private var foodSpotIndex = 0
    @Published private(set) var worldActionLine = ""
    /// Toggle between full 102-joint CPU physics (`100%`) and high-level
    /// octopus/descending-neuron mode (`DN`, skips 10 kHz physics for 60 FPS).
    @Published var controlMode: ControlMode = .dnOctopus
    @Published private(set) var dnStateLabel = "idle"
    @Published private(set) var dnFlying = false
    @Published private(set) var leftEyeImage: UIImage?
    @Published private(set) var rightEyeImage: UIImage?
    @Published private(set) var leftEyeDrive: Double = 0
    @Published private(set) var rightEyeDrive: Double = 0

    // MARK: - Live pose tuning (the debug sheet)
    /// Stance fraction of the stride (0.35...0.75). Default matches the
    /// CPG-ish 0.58 the armadillo paper and Drosophila kinematics suggest.
    @Published var tuningDuty: Double = 0.58
    /// Coxa swing / stride amplitude multiplier.
    @Published var tuningAmpScale: Double = 1.0
    /// Femur/tibia lift multiplier.
    @Published var tuningLiftScale: Double = 1.0
    /// Gait frequency multiplier (CPG base frequency).
    @Published var tuningHzScale: Double = 1.0
    /// Wing fold offsets added to the GFly fold constants (rad); the port
    /// mirrors them the same way it mirrors the constants.
    @Published var tuningFoldYaw: Double = 0.0
    @Published var tuningFoldPitch: Double = 0.0
    @Published var tuningFoldRoll: Double = 0.0
    /// Wingbeat stroke amplitude multiplier.
    @Published var tuningStrokeAmp: Double = 1.0
    /// Wingbeat frequency multiplier.
    @Published var tuningWingHz: Double = 1.0
    /// Flip the sign of one joint drive — fixes inverted joints on device
    /// without a rebuild.
    @Published var tuningFlipSwing: Bool = false
    @Published var tuningFlipFemur: Bool = false
    @Published var tuningFlipTibia: Bool = false
    @Published var tuningFlipWingFwd: Bool = false
    /// Behaviour forced by the pose-tuning sheet; `.auto` = brain decides.
    @Published var posePreview: PosePreviewMode = .auto
    /// Transient feedback for the Copy button (cleared after ~1.5 s).
    @Published private(set) var poseCopied = false

    /// The shipped defaults, for the Reset button.
    static let poseTuningDefaults: (duty: Double, amp: Double, lift: Double, hz: Double,
                                    foldYaw: Double, foldPitch: Double, foldRoll: Double,
                                    strokeAmp: Double, wingHz: Double) =
        (0.58, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0)

    func resetPoseTuning() {
        let d = Self.poseTuningDefaults
        tuningDuty = d.duty
        tuningAmpScale = d.amp
        tuningLiftScale = d.lift
        tuningHzScale = d.hz
        tuningFoldYaw = d.foldYaw
        tuningFoldPitch = d.foldPitch
        tuningFoldRoll = d.foldRoll
        tuningStrokeAmp = d.strokeAmp
        tuningWingHz = d.wingHz
        tuningFlipSwing = false
        tuningFlipFemur = false
        tuningFlipTibia = false
        tuningFlipWingFwd = false
        posePreview = .auto
    }

    /// Copies the tuned values as clean JSON, ready to paste into a source
    /// file or a message — the fastest way to fold a device-tuned pose back
    /// into the code.
    func copyPoseTuning() {
        let payload: [String: Any] = [
            "duty": tuningDuty,
            "ampScale": tuningAmpScale,
            "liftScale": tuningLiftScale,
            "hzScale": tuningHzScale,
            "foldYaw": tuningFoldYaw,
            "foldPitch": tuningFoldPitch,
            "foldRoll": tuningFoldRoll,
            "strokeAmp": tuningStrokeAmp,
            "wingHz": tuningWingHz,
            "flipSwing": tuningFlipSwing,
            "flipFemur": tuningFlipFemur,
            "flipTibia": tuningFlipTibia,
            "flipWingFwd": tuningFlipWingFwd,
            "posePreview": posePreview.rawValue,
        ]
        if let data = try? JSONSerialization.data(withJSONObject: payload,
                                                  options: [.prettyPrinted, .sortedKeys]),
           let json = String(data: data, encoding: .utf8) {
            UIPasteboard.general.string = json
        }
        poseCopied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
            self?.poseCopied = false
        }
    }

    private var dnPos = SIMD3<Double>(0, 0, 0)
    private var dnYaw: Double = 0
    private var prevEyeLumL: Float = 0.5
    private var prevEyeLumR: Float = 0.5
    private var dnGaitPhase: Double = 0
    private var dnAnimClock: Double = 0
    private var dnFlightAlt: Double = 0
    private var dnTargetAlt: Double = 0
    private var dnSpeed: Double = 0
    private var dnTurnRate: Double = 0
    private var dnBaseZ: Double = 0
    private struct GFlyLegRig {
        let id: String
        let legIndex: Int        // 0 = T1 (front), 1 = T2 (mid), 2 = T3 (hind)
        let swingIdx: Int
        let swingSign: Double
        let coxaAbductIdx: Int?
        let coxaTwistIdx: Int?
        let femurIdx: Int
        let femurLift: Double
        let femurUp: Double
        let femurTwistIdx: Int?
        let tibiaIdx: Int
        let tibiaLift: Double
        let tarsusIdx: Int?
        let tarsusFlexSign: Double
        let offset: Double
        let left: Bool
    }
    private var dnWingOpen: Double = 0
    private var dnWingPhase: Double = 0
    private var dnFidgetSeed: Double = Double.random(in: 0..<100)
    private var dnGFlyLegs: [GFlyLegRig] = []
    private var dnMirrorSign: [String: Double] = [:]
    private var dnWingFwdLeft: Double = 1.0
    private var dnJointIndexByName: [String: Int] = [:]
    private var dnJointTargets: [Int: Double] = [:]
    private var dnJointIsWing: [Bool] = []
    private var dnJointsReady = false
    private var dnPoseInitialized = false
    private var worldMasksApplied = false
    // Brain-driven closed-loop motor pool EMA baselines (zero hardcoded behavior timers)
    private var dnLeftLegRate: Double = 0
    private var dnRightLegRate: Double = 0
    private var dnFrontLegRate: Double = 0
    private var dnMidRearLegRate: Double = 0
    private var dnWingPowerRate: Double = 0
    private var dnWingSteerDiff: Double = 0
    private var dnDescRate: Double = 0
    private var dnBaseLeftLeg: Double = 0
    private var dnBaseRightLeg: Double = 0
    private var dnBaseWingPower: Double = 0
    private var dnBaseWingSteer: Double = 0
    private var dnBaseFrontBias: Double = 0
    private var dnScaleLeftLeg: Double = 2.5
    private var dnScaleRightLeg: Double = 2.5
    private var dnScaleWingPower: Double = 3.0
    private var dnScaleWingSteer: Double = 2.5
    private var dnScaleFrontBias: Double = 2.0
    private var dnBaseInitialized = false
    private var lastRateGeneration: Int = -1
    // Muscle low-pass filtered rates (smooths raw spike-rate jitter) + hysteresis latch
    private var smLeftLeg: Double = 0
    private var smRightLeg: Double = 0
    private var smFrontLeg: Double = 0
    private var smMidRearLeg: Double = 0
    private var smWingPower: Double = 0
    private var smWingSteer: Double = 0
    private var dnWingLatched = false
    private var dnWalkLatched = false
    private var dnGroomLatched = false
    private var dnContactTactile: Double = 0
    private var dnFlightVelZ: Double = 0
    struct BrainSample {
        let t: Double
        let legL: Double
        let legR: Double
        let wing: Double
        let frontBias: Double
        let descHz: Double
        let odor: Double
        let state: Int // 0=rest, 1=walk, 2=groom, 3=feed, 4=fly
    }
    @Published private(set) var dnTelemetry: [BrainSample] = []
    @Published private(set) var dnEventLog: [String] = []
    private var dnLastLoggedState: String = ""
    private var dnLastCollisionLogT: Double = -10
    private var dnLastSampleT: Double = -10
    private var dnCollisionCount: Int = 0
    private var dnSmoothSpeed: Double = 0
    private var dnSmoothTurn: Double = 0
    // NeuroMechFly v2-inspired coupled-oscillator CPG + smooth behavior blends
    private var dnCPGPhases: [Double] = [0, .pi, 0, .pi, 0, .pi] // T1L, T2L, T3L, T1R, T2R, T3R
    private var dnCPGAmps: [Double] = [0, 0, 0, 0, 0, 0]
    private var dnFlightBlend: Double = 0
    private var dnWalkBlend: Double = 0
    private var dnGroomBlend: Double = 0
    private var dnFeedBlend: Double = 0
    private var dnBrainUpdates: Int = 0
    private var dnLeftPools: [String] = []
    private var dnRightPools: [String] = []
    private var dnFrontPools: [String] = []
    private var dnMidRearPools: [String] = []
    private var dnPoolsIndexed = false


    /// The body's rotation as the halteres report it, degrees per second, body
    /// frame: `(roll, pitch, yaw)` about the fly's own axes. This is a *sensed*
    /// value, not the solver's — it has been through the pair's sensitivity
    /// axes and the afferents' lag (item 7), which is why it is worth showing
    /// next to the drives it becomes.
    @Published private(set) var gyroRateDPS = SIMD3<Double>.zero
    /// What the gyro put on each haltere population, in the app's tone units.
    @Published private(set) var gyroDriveLeft = 0.0
    @Published private(set) var gyroDriveRight = 0.0
    /// Set when the connectome has no haltere afferents: the body still turns,
    /// but nothing in this build feels it.
    @Published private(set) var gyroNote = ""

    /// How many 1 ms steps of connectome this screen asks for per frame. Started
    /// at 4 and moved by what the device actually manages, the same way the Map
    /// screen's renderer moves its own.
    private var cordStepsPerFrame = 1
    private var lastCordMS = 0

    private var link: CADisplayLink?
    private var last: CFTimeInterval = 0
    private var lastPublish: CFTimeInterval = 0

    init(world: FlyWorld, live: FlyLiveBody, engine: BrainEngine?) {
        self.world = world
        self.live = live
        self.engine = engine
        let v = world.viewLimits
        self.limits = v
        self.rig = WorldRig(mainFov: v.fovY, paneFov: v.paneFovY,
                            paneDistance: v.pane)
        self.distance = v.home
        world.scene.rootNode.addChildNode(rig.root)
        world.apply(live: live)
        // Initialize DN pose + joint cache before the first display-link tick.
        initDNPoseIfNeeded()
        ensureDNLegCache()
    }

    private func initDNPoseIfNeeded() {
        guard !dnPoseInitialized else { return }
        dnPoseInitialized = true
        let dyn = live.dynamics
        dnPos = SIMD3<Double>(dyn.rootPos.x, dyn.rootPos.y, dyn.rootPos.z)
        dnBaseZ = dyn.rootPos.z
        let initQ = dyn.rootQuat
        // FlyDynamics stores Quat as SIMD4(w, x, y, z) -> (.x, .y, .z, .w)
        dnYaw = atan2(2.0 * (initQ.x * initQ.w + initQ.y * initQ.z),
                      1.0 - 2.0 * (initQ.z * initQ.z + initQ.w * initQ.w))
    }

    // No `deinit { stop() }`: a CADisplayLink retains its target, so a display
    // link that is still scheduled is a display link that keeps this object
    // alive — the deinit could never run while there was anything to stop. The
    // screen's `.onDisappear` calls `stop()`, and `stop()` invalidates the link,
    // which is the only thing that can actually end the loop.

    func start() {
        guard link == nil else { return }
        live.dynamics.domeRadius = 0.62
        attachCord()
        last = 0
        let l = CADisplayLink(target: self, selector: #selector(tick(_:)))
        l.add(to: .main, forMode: .common)
        link = l
    }

    func stop() {
        link?.invalidate()
        link = nil
    }

    /// Build the loop and give it to the animal, once the connectome is up.
    ///
    /// From here on nothing on this screen decides anything: the body advances,
    /// asks the cord what its muscles should be doing, and the cord answers from
    /// the pools of the connectome that is running behind it. If the connectome
    /// is not loaded yet the animal keeps its tone and the HUD says so.
    private func attachCord() {
        guard cord == nil, let engine, engine.isReady,
              let sim = engine.simulation else {
            if engine == nil {
                cordLine = "no connectome loaded — muscle tone only"
            } else if engine?.isReady != true {
                cordLine = "connecting spinal cord… (loading connectome)"
            }
            return
        }
        let source = SimulationRateSource(engine: sim, groups: engine.groupNames)
        let c = FlyCord(asset: live.asset, source: source)
        // The gyro's geometry comes from the world the tool wrote, not from a
        // second copy in the app: `tools/haltere_gyro.py --write` measures the
        // haltere pair out of the body model and puts the two sensitivity axes
        // and the constants in `world.json`.
        c.gyro = HaltereGyro(spec: world.haltereSpec)
        // The wings (item 6): their geometry and their constants come from the
        // same world file, measured by `tools/wing_aero.py --write`. The body
        // asks the cord for the four wing pools' rates once per millisecond and
        // the aero model turns them into a wrench on the thorax — the animal
        // moves because it is pushed, and nothing on this screen pushes it.
        c.wings = WingAero(spec: world.wingSpec)
        live.attachWings(spec: world.wingSpec)
        live.wingRates = { [weak c] in c?.wingRates ?? [:] }
        cord = c
        live.cordIntervalMs = 1.0
        live.drive = { [weak c] p in c?.update(dtMs: 1.0, proprio: p) ?? [] }
        if c.missingGroups.isEmpty {
            cordLine = c.summary
        } else {
            // A name the connectome does not have would read as a silent pool,
            // which looks exactly like an animal doing nothing. Say so instead.
            cordLine = "\(c.missingGroups.count) of "
                     + "\(c.missingGroups.count + c.poolsPresent) groups missing"
        }
        if !c.hasWingGroups {
            cordLine += " · no wing pools: the animal cannot leave the floor"
        }
    }

    /// Advance the connectome by as much as this frame can afford, and measure
    /// what that turned out to be. The cord runs in the same 1 ms steps the
    /// connectome's own timestep is; there is no interpolation and no skipping.
    private func pumpCord(wallSeconds: Double) {
        guard let engine, engine.isReady else { return }
        // A frame may ask for at most the cord's nominal rate plus a fifth, so a
        // long frame (a rotation, a background app coming back) cannot turn into
        // a hundred-step catch-up that stalls the next one.
        if eyeCapture == nil {
            eyeCapture = WorldEyeCapture(device: engine.device, world: world)
        }
        let nowWall = CFAbsoluteTimeGetCurrent()
        let foodPosF = SIMD3<Float>(Float(world.odorField.source.x),
                                    Float(world.odorField.source.y),
                                    Float(world.odorField.source.z))
        let loomPosF: SIMD3<Float>? = (loomingNode?.isHidden == false)
            ? loomingNode.map { SIMD3<Float>($0.position.x, $0.position.y, $0.position.z) }
            : nil
        let (leftEyeTex, rightEyeTex) = eyeCapture?.captureIfNeeded(
            leftCamera: rig.left,
            rightCamera: rig.right,
            foodPos: foodPosF,
            loomPos: loomPosF,
            now: nowWall) ?? (nil, nil)
        if let ec = eyeCapture, ec.framesCaptured > 0 {
            if leftEyeImage !== ec.leftImage { leftEyeImage = ec.leftImage }
            if rightEyeImage !== ec.rightImage { rightEyeImage = ec.rightImage }
            leftEyeDrive = Double(ec.leftLuminance)
            rightEyeDrive = Double(ec.rightLuminance)
            eyeVisionLine = String(format: "raycast eyes · L %.2f R %.2f (%d)",
                                   ec.leftLuminance, ec.rightLuminance, ec.framesCaptured)
        }
        // Push real world senses into the connectome & read real motor pool firing rates.
        let nowPump = CFAbsoluteTimeGetCurrent()
        if nowPump - lastCordPumpTime >= 0.045 {
            lastCordPumpTime = nowPump
            if let sim = engine.simulation {
                indexDNPoolsIfNeeded(sim: sim, groups: engine.groupNames)
                // Gentle intrinsic tonic arousal modulated by real sensory salience
                // (never forcing a hard 2.5 blast so the fly can rest, explore, or react naturally).
                let opticSalience = min(1.0, abs(leftEyeDrive - rightEyeDrive) * 2.5)
                let arousal = Float(1.05 + min(0.95, odorDrive * 0.45 + opticSalience * 0.55 + dnContactTactile * 0.65))
                sim.setGroupDrive("descending", arousal)
                sim.setGroupDrive("sensory_olfactory", Float(odorDrive))
                let yawRate = Float(dnTurnRate)
                sim.setGroupDrive("sensory_haltere_left", max(0, 1.0 + yawRate * 0.35))
                sim.setGroupDrive("sensory_haltere_right", max(0, 1.0 - yawRate * 0.35))
            }
            let affordable = Int((wallSeconds * 1000.0 * 1.2).rounded(.up))
            engine.pump(count: min(cordStepsPerFrame, max(1, affordable)),
                        leftEye: leftEyeTex, rightEye: rightEyeTex)
        }
        // Only harvest motor pool rates when the GPU has actually completed a new batch.
        if let sim = engine.simulation, sim.rateUpdateGeneration != lastRateGeneration {
            lastRateGeneration = sim.rateUpdateGeneration
            readDNMotorPools(sim: sim)
        }

        // Adapt on what the connectome actually managed over the last window, so
        // a slow phone runs the cord slowly and says so rather than pretending.
        let now = CFAbsoluteTimeGetCurrent()
        if lastCordAdapt == 0 {
            lastCordAdapt = now
            lastCordPulse = engine.stats.simulatedMilliseconds
            return
        }
        let window = now - lastCordAdapt
        if window >= 0.5 {
            let advanced = Double(engine.stats.simulatedMilliseconds - lastCordPulse)
            cordRealtime = advanced / 1000.0 / window
            lastCordAdapt = now
            lastCordPulse = engine.stats.simulatedMilliseconds
            if cordRealtime < 0.85 && cordStepsPerFrame > 1 {
                cordStepsPerFrame -= 1
            } else if cordRealtime > 1.0 && cordStepsPerFrame < 2 {
                cordStepsPerFrame += 1
            }
        }
        if let c = cord {
            cordLine = c.summary
            let loudest = c.loudestPools(3)
                .map { String(format: "%@ %.1f", $0.0, $0.1) }
                .joined(separator: " · ")
            // The readout line carries the three numbers that separate the
            // ways the pools can read zero: the connectome's own spike rate
            // (a GPU-written counter), the size of the group machinery, and the
            // group tallies the per-pool rates are divided out of. A screenshot
            // of this line is comparable, number for number, with
            // `python3 tools/pool_probe.py --only device` on the same binary.
            // `engine` is this screen's BrainEngine, and it is not optional
            // here — the readout line lives on the SimulationEngine it owns.
            cordDetail = String(format: "over %d ms · %@ · loudest %@",
                                engine.stats.simulatedMilliseconds,
                                engine.simulation?.readoutLine ?? "no simulation",
                                loudest.isEmpty ? "—" : loudest)
        }
    }

    private var lastCordPumpTime: CFTimeInterval = 0
    private var lastCordAdapt: CFTimeInterval = 0
    private var lastCordPulse = 0


    /// Place the real banana dish + odor source at a new spot near the fly.
    /// No scripted eating or walking — the fly senses it strictly through its
    /// antennae (`OdorField`) and outward 3D compound eyes (`WorldEyeCapture`).
    func dropFood() {
        let c = world.centre()
        let bodyRot = quatToMat(live.dynamics.rootQuat)
        let offsets: [Vec3] = [
            Vec3(0.24, 0.0, 0.0),    // straight ahead
            Vec3(0.22, 0.14, 0.0),   // front-left
            Vec3(0.22, -0.14, 0.0),  // front-right
            Vec3(0.16, 0.0, 0.0),    // close in front
        ]
        let local = offsets[foodSpotIndex % offsets.count]
        foodSpotIndex &+= 1
        let off = bodyRot * local
        let target = SIMD3<Double>(Double(c.x) + off.x,
                                   Double(c.y) + off.y,
                                   Double(world.floor))
        world.placeFood(at: target)
        worldActionLine = "food placed — antennae & eyes sense it"
        appendBrainEvent(String(format: "%.1fs • FOOD placed", dnAnimClock))
    }

    /// Launch a real dark looming sphere straight toward the fly's head so both
    /// compound eyes see an expanding shadow through `WorldEyeCapture`.
    /// Zero scripted escape — any reaction comes purely from the connectome.
    func throwObject() {
        let c = world.centre()
        let bodyRot = quatToMat(live.dynamics.rootQuat)
        let side: Double = Bool.random() ? 0.10 : -0.10
        let localStart = Vec3(0.55, side, 0.06)
        let localEnd = Vec3(0.08, 0.0, 0.03)
        let ws = bodyRot * localStart
        let we = bodyRot * localEnd
        loomingOrigin = SIMD3<Double>(Double(c.x) + ws.x, Double(c.y) + ws.y, Double(c.z) + ws.z)
        loomingTarget = SIMD3<Double>(Double(c.x) + we.x, Double(c.y) + we.y, Double(c.z) + we.z)
        loomingStart = CFAbsoluteTimeGetCurrent()
        appendBrainEvent(String(format: "%.1fs • THROW looming", dnAnimClock))

        let node: SCNNode
        if let existing = loomingNode {
            node = existing
        } else {
            let sphere = SCNSphere(radius: 0.045)
            let mat = SCNMaterial()
            mat.diffuse.contents = UIColor(red: 0.12, green: 0.12, blue: 0.14, alpha: 1)
            mat.roughness.contents = 0.5
            sphere.materials = [mat]
            let n = SCNNode(geometry: sphere)
            n.name = "looming_object"
            world.scene.rootNode.addChildNode(n)
            loomingNode = n
            node = n
        }
        node.isHidden = false
        node.position = SCNVector3(Float(loomingOrigin.x), Float(loomingOrigin.y), Float(loomingOrigin.z))
        worldActionLine = "object looming toward eyes"
    }

    private func updateLooming(now: CFTimeInterval) {
        guard let node = loomingNode, !node.isHidden else { return }
        let elapsed = now - loomingStart
        if elapsed >= loomingDuration {
            node.isHidden = true
            worldActionLine = ""
            return
        }
        let u = min(1.0, max(0.0, elapsed / loomingDuration))
        let pos = loomingOrigin + (loomingTarget - loomingOrigin) * u
        node.position = SCNVector3(Float(pos.x), Float(pos.y), Float(pos.z))
    }

    func toggleControlMode() {
        if controlMode == .fullPhysics {
            dnPos = SIMD3<Double>(live.dynamics.rootPos.x, live.dynamics.rootPos.y, live.dynamics.rootPos.z)
            dnBaseZ = live.dynamics.rootPos.z
            let q = live.dynamics.rootQuat
            dnYaw = atan2(2.0 * (q.x * q.w + q.y * q.z), 1.0 - 2.0 * (q.z * q.z + q.w * q.w))
            ensureDNLegCache()
            controlMode = .dnOctopus
            worldActionLine = "DN mode — high-level brain intent (60 FPS)"
        } else {
            controlMode = .fullPhysics
            dnStateLabel = "physics"
            worldActionLine = "100% mode — full 102-joint physics"
        }
    }

    func toggleFlight() {
        if controlMode != .dnOctopus {
            toggleControlMode()
        }
        ensureDNLegCache()
        if dnFlying || dnTargetAlt > 0.01 {
            dnFlying = false
            dnTargetAlt = 0.0
        } else {
            dnFlying = true
            dnTargetAlt = 0.38
        }
    }

    /// Lightweight octopus/DN step: skips the heavy 102-joint CPU solver while
    /// keeping the real connectome, real 3D compound eyes, and real odor plume
    /// running. Implements differential turning tripod gait, standing fidget,
    /// anterior grooming (front-leg rubbing), and looming-escape takeoff/flight.
    private func indexDNPoolsIfNeeded(sim: SimulationEngine, groups: [String]) {
        guard !dnPoolsIndexed else { return }
        dnPoolsIndexed = true
        dnLeftPools = groups.filter { $0.hasPrefix("pool:") && $0.contains("_left:") }
        dnRightPools = groups.filter { $0.hasPrefix("pool:") && $0.contains("_right:") }
        dnFrontPools = groups.filter { $0.hasPrefix("pool:T1_") }
        dnMidRearPools = groups.filter { $0.hasPrefix("pool:T2_") || $0.hasPrefix("pool:T3_") }
    }

    private func readDNMotorPools(sim: SimulationEngine) {
        func avgSmooth(_ names: [String]) -> Double {
            guard !names.isEmpty else { return 0 }
            var s = 0.0
            for n in names { s += Double(sim.groupRateSmooth(n)) }
            return s / Double(names.count)
        }
        dnLeftLegRate = avgSmooth(dnLeftPools)
        dnRightLegRate = avgSmooth(dnRightPools)
        dnFrontLegRate = avgSmooth(dnFrontPools)
        dnMidRearLegRate = avgSmooth(dnMidRearPools)
        let wpL = Double(sim.groupRateSmooth("motor_wing_power_left"))
        let wpR = Double(sim.groupRateSmooth("motor_wing_power_right"))
        let wsL = Double(sim.groupRateSmooth("motor_wing_steering_left"))
        let wsR = Double(sim.groupRateSmooth("motor_wing_steering_right"))
        dnWingPowerRate = (wpL + wpR) * 0.5
        dnWingSteerDiff = wsL - wsR
        dnDescRate = Double(sim.groupRateSmooth("descending"))

        // Second-stage insect-muscle fusion low-pass filter
        let k = dnBrainUpdates == 0 ? 1.0 : 0.14
        smLeftLeg += (dnLeftLegRate - smLeftLeg) * k
        smRightLeg += (dnRightLegRate - smRightLeg) * k
        smFrontLeg += (dnFrontLegRate - smFrontLeg) * k
        smMidRearLeg += (dnMidRearLegRate - smMidRearLeg) * k
        smWingPower += (dnWingPowerRate - smWingPower) * k
        smWingSteer += (dnWingSteerDiff - smWingSteer) * k
        let frontRaw = smFrontLeg - smMidRearLeg

        // Wait for 12 completed GPU batches so the LIF network exits its startup transient
        if !dnBaseInitialized && dnBrainUpdates >= 12 {
            dnBaseLeftLeg = smLeftLeg
            dnBaseRightLeg = smRightLeg
            dnBaseWingPower = smWingPower
            dnBaseWingSteer = smWingSteer
            dnBaseFrontBias = frontRaw
            dnBaseInitialized = true
        } else if dnBaseInitialized {
            // Very slow per-pool homeostatic baseline & adaptive scale tracking
            // so natural L/R resting asymmetry in BANC never causes endless spinning.
            let a = 0.010
            dnBaseLeftLeg += (smLeftLeg - dnBaseLeftLeg) * a
            dnBaseRightLeg += (smRightLeg - dnBaseRightLeg) * a
            dnBaseWingPower += (smWingPower - dnBaseWingPower) * a
            dnBaseWingSteer += (smWingSteer - dnBaseWingSteer) * a
            dnBaseFrontBias += (frontRaw - dnBaseFrontBias) * a

            let sa = 0.025
            dnScaleLeftLeg = max(1.5, dnScaleLeftLeg + (abs(smLeftLeg - dnBaseLeftLeg) - dnScaleLeftLeg) * sa)
            dnScaleRightLeg = max(1.5, dnScaleRightLeg + (abs(smRightLeg - dnBaseRightLeg) - dnScaleRightLeg) * sa)
            dnScaleWingPower = max(2.0, dnScaleWingPower + (abs(smWingPower - dnBaseWingPower) - dnScaleWingPower) * sa)
            dnScaleWingSteer = max(1.5, dnScaleWingSteer + (abs(smWingSteer - dnBaseWingSteer) - dnScaleWingSteer) * sa)
            dnScaleFrontBias = max(1.5, dnScaleFrontBias + (abs(frontRaw - dnBaseFrontBias) - dnScaleFrontBias) * sa)
        }
        dnBrainUpdates &+= 1
        cordLine = String(format: "DN brain %d · desc %.1f Hz · L %.1f R %.1f · wing %.1f",
                          dnBrainUpdates, dnDescRate, smLeftLeg, smRightLeg, smWingPower)

        let stateCode: Int
        if dnFlying || dnWingLatched { stateCode = 4 }
        else if dnWalkLatched { stateCode = 1 }
        else if dnGroomLatched { stateCode = 2 }
        else if odorDrive > 0.12 { stateCode = 3 }
        else { stateCode = 0 }

        if dnAnimClock - dnLastSampleT >= 0.08 {
            dnLastSampleT = dnAnimClock
            let zL = dnBaseInitialized ? (smLeftLeg - dnBaseLeftLeg) / dnScaleLeftLeg : 0.0
            let zR = dnBaseInitialized ? (smRightLeg - dnBaseRightLeg) / dnScaleRightLeg : 0.0
            let zW = dnBaseInitialized ? (smWingPower - dnBaseWingPower) / dnScaleWingPower : 0.0
            let zF = dnBaseInitialized ? (frontRaw - dnBaseFrontBias) / dnScaleFrontBias : 0.0
            dnTelemetry.append(BrainSample(
                t: dnAnimClock, legL: zL, legR: zR, wing: zW,
                frontBias: zF, descHz: dnDescRate, odor: odorDrive, state: stateCode
            ))
            if dnTelemetry.count > 60 {
                dnTelemetry.removeFirst(dnTelemetry.count - 60)
            }
        }
        if dnStateLabel != dnLastLoggedState {
            dnLastLoggedState = dnStateLabel
            appendBrainEvent(String(format: "%.1fs → %@ (w=%.2f L=%.2f R=%.2f T1=%.2f od=%.2f)",
                                    dnAnimClock, dnStateLabel,
                                    dnBaseInitialized ? (smWingPower - dnBaseWingPower) / dnScaleWingPower : 0,
                                    dnBaseInitialized ? (smLeftLeg - dnBaseLeftLeg) / dnScaleLeftLeg : 0,
                                    dnBaseInitialized ? (smRightLeg - dnBaseRightLeg) / dnScaleRightLeg : 0,
                                    dnBaseInitialized ? (frontRaw - dnBaseFrontBias) / dnScaleFrontBias : 0,
                                    odorDrive))
        }
    }

    private func appendBrainEvent(_ line: String) {
        dnEventLog.append(line)
        if dnEventLog.count > 30 {
            dnEventLog.removeFirst(dnEventLog.count - 30)
        }
    }

    func exportBrainLog() -> String {
        var lines: [String] = [
            "=== FlyBrain Telemetry Log ===",
            String(format: "baseL=%.3f baseR=%.3f baseWing=%.3f updates=%d collisions=%d",
                   dnBaseLeftLeg, dnBaseRightLeg, dnBaseWingPower, dnBrainUpdates, dnCollisionCount),
            "--- Events ---"
        ]
        lines.append(contentsOf: dnEventLog)
        lines.append("--- Recent Samples (t,state,legL,legR,wing,T1bias,descHz,odor) ---")
        for s in dnTelemetry.suffix(30) {
            lines.append(String(format: "%.2f,%d,%.3f,%.3f,%.3f,%.3f,%.1f,%.3f",
                                s.t, s.state, s.legL, s.legR, s.wing, s.frontBias, s.descHz, s.odor))
        }
        return lines.joined(separator: "\n")
    }

    /// Brain-driven locomotion: reads real connectome motor pool firing rates
    /// (left/right legs, front vs mid/rear legs, wing power/steering) with NO
    /// hardcoded evade timer, NO fixed feeding/grooming cycle, and NO scripted turn.
    private func stepDNMode(dt: Double) {
        initDNPoseIfNeeded()
        ensureDNLegCache()
        let clampedDt = min(0.05, max(0.0, dt))
        dnAnimClock += clampedDt
        // Natural decay of tactile bump sensation fed back to the brain's arousal
        dnContactTactile = max(0.0, dnContactTactile - clampedDt * 1.4)

        // Read genuine left/right retinal luminance deltas from the raycast eyes.
        let nowLumL = eyeCapture?.leftLuminance ?? prevEyeLumL
        let nowLumR = eyeCapture?.rightLuminance ?? prevEyeLumR
        let dL = Double(nowLumL - prevEyeLumL)
        let dR = Double(nowLumR - prevEyeLumR)
        prevEyeLumL = nowLumL
        prevEyeLumR = nowLumR

        // Dimensionless per-pool normalized motor modulation (removes L/R resting asymmetry)
        let zLegL = dnBaseInitialized ? max(-3.0, min(3.0, (smLeftLeg - dnBaseLeftLeg) / dnScaleLeftLeg)) : 0.0
        let zLegR = dnBaseInitialized ? max(-3.0, min(3.0, (smRightLeg - dnBaseRightLeg) / dnScaleRightLeg)) : 0.0
        let legSum = (zLegL + zLegR) * 0.5
        let legDiff = zLegR - zLegL
        let wingDelta = dnBaseInitialized ? max(-3.0, min(3.0, (smWingPower - dnBaseWingPower) / dnScaleWingPower)) : 0.0
        let wingSteer = dnBaseInitialized ? max(-3.0, min(3.0, (smWingSteer - dnBaseWingSteer) / dnScaleWingSteer)) : 0.0
        let frontBias = dnBaseInitialized ? max(-3.0, min(3.0, ((smFrontLeg - smMidRearLeg) - dnBaseFrontBias) / dnScaleFrontBias)) : 0.0

        // Wide Schmitt-trigger hysteresis latches on normalized signals (zero jitter/chatter!)
        if dnWingLatched {
            if wingDelta < 0.35 { dnWingLatched = false }
        } else {
            if wingDelta > 1.35 { dnWingLatched = true }
        }

        let speedScale = max(0.0, min(1.0, (legSum + 0.25) / 1.85))
        if dnWalkLatched {
            if speedScale < 0.14 { dnWalkLatched = false }
        } else {
            if speedScale > 0.36 { dnWalkLatched = true }
        }

        if dnGroomLatched {
            if frontBias < 0.40 || dnWalkLatched { dnGroomLatched = false }
        } else {
            if frontBias > 1.15 && !dnWalkLatched { dnGroomLatched = true }
        }

        let wingActive = dnFlying || dnWingLatched
        // Purely neural turning torque + subtle bilateral optic-flow asymmetry
        let brainTurn = max(-1.35, min(1.35, (legDiff * 0.42) + (wingSteer * 0.28)))
        let eyeTurn = max(-0.45, min(0.45, (dR - dL) * 1.4))

        var targetSpeed: Double
        var targetTurn: Double
        var grooming = false
        var feeding = false

        if wingActive {
            dnStateLabel = dnFlying ? "flying (manual)" : "flying (brain wing pools)"
            targetSpeed = max(0.16, 0.20 + speedScale * 0.20)
            targetTurn = max(-1.5, min(1.5, brainTurn + eyeTurn))
            if !dnFlying {
                dnTargetAlt = max(0.0, min(1.4, (wingDelta - 0.35) * 0.55))
            }
        } else {
            if !dnFlying { dnTargetAlt = 0.0 }
            if dnWalkLatched {
                dnStateLabel = odorDrive > 0.08 ? "foraging (brain)" : "walking (brain)"
                targetSpeed = 0.05 + speedScale * 0.22
                targetTurn = max(-1.4, min(1.4, brainTurn + eyeTurn))
            } else if dnGroomLatched {
                dnStateLabel = "grooming (brain T1)"
                grooming = true
                targetSpeed = 0.0
                targetTurn = brainTurn * 0.12
            } else if odorDrive > 0.12 {
                dnStateLabel = "feeding (odor)"
                feeding = true
                targetSpeed = 0.0
                targetTurn = brainTurn * 0.12
            } else {
                dnStateLabel = dnBaseInitialized ? "resting (brain)" : "warming up brain…"
                targetSpeed = 0.0
                targetTurn = brainTurn * 0.08
            }
        }

        // Debug sheet: pin the animal into one behaviour regardless of what
        // the brain is doing, so a pose can be tuned in isolation.
        switch posePreview {
        case .auto:
            break
        case .forceWalk:
            targetSpeed = 0.18; targetTurn = 0.0; grooming = false; feeding = false
            dnFlying = false; dnTargetAlt = 0.0
        case .forceIdle:
            targetSpeed = 0.0; targetTurn = 0.0; grooming = false; feeding = false
            dnFlying = false; dnTargetAlt = 0.0
        case .forceGroom:
            targetSpeed = 0.0; targetTurn = 0.0; grooming = true; feeding = false
            dnFlying = false; dnTargetAlt = 0.0
        case .forceFly:
            targetSpeed = 0.26; targetTurn = 0.0; grooming = false; feeding = false
            dnFlying = true; dnTargetAlt = 1.1
        }

        // Smooth physical velocity & angular momentum (natural damping, zero snapping)
        let velLerp = min(1.0, clampedDt * 3.2)
        let turnLerp = min(1.0, clampedDt * 3.8)
        dnSmoothSpeed += (targetSpeed - dnSmoothSpeed) * velLerp
        dnSmoothTurn += (targetTurn - dnSmoothTurn) * turnLerp

        // Smooth vertical flight inertia (wing lift vs gentle drag/gravity)
        let altErr = dnTargetAlt - dnFlightAlt
        let desiredVelZ = max(-0.65, min(0.75, altErr * 2.1))
        dnFlightVelZ += (desiredVelZ - dnFlightVelZ) * min(1.0, clampedDt * 4.2)
        dnFlightAlt = max(0.0, dnFlightAlt + dnFlightVelZ * clampedDt)
        if dnFlightAlt < 0.003 && dnTargetAlt == 0 {
            dnFlightAlt = 0
            dnFlightVelZ = 0
        }

        let speed = dnSmoothSpeed
        let turnRate = dnSmoothTurn
        dnSpeed = speed
        dnTurnRate = turnRate
        dnYaw += turnRate * clampedDt

        // Advance with desired horizontal velocity vector
        var vx = cos(dnYaw) * speed
        var vy = sin(dnYaw) * speed
        dnPos.x += vx * clampedDt
        dnPos.y += vy * clampedDt

        // Pure physical AABB collision & surface sliding (NO scripted yaw bounce).
        // Contact feeds `dnContactTactile` back to the brain so the animal senses it.
        var bodyPos3 = SIMD3<Double>(dnPos.x, dnPos.y, dnBaseZ + dnFlightAlt)
        var hitNormal = SIMD3<Double>.zero
        let hitObstacle = world.resolveCollision(pos: &bodyPos3, radius: 0.14, normal: &hitNormal)
        dnPos.x = bodyPos3.x
        dnPos.y = bodyPos3.y
        if hitObstacle {
            // Remove only the velocity component pointing into the surface so it glides cleanly.
            let vn = vx * hitNormal.x + vy * hitNormal.y
            if vn < 0 {
                vx -= vn * hitNormal.x
                vy -= vn * hitNormal.y
                dnSmoothSpeed = (vx * vx + vy * vy).squareRoot()
            }
            dnContactTactile = min(1.0, dnContactTactile + 0.45)
            dnCollisionCount &+= 1
            if dnAnimClock - dnLastCollisionLogT >= 1.5 {
                dnLastCollisionLogT = dnAnimClock
                appendBrainEvent(String(format: "%.1fs • TOUCH obstacle (%.2f, %.2f)", dnAnimClock, dnPos.x, dnPos.y))
            }
        }

        applyDNTripodPose(dt: clampedDt, grooming: grooming, feeding: feeding)
    }

    private func ensureDNLegCache() {
        guard !dnJointsReady else { return }
        dnJointsReady = true
        let dyn = live.dynamics

        // Index joints by name and flag wing/haltere joints (which snap without easing).
        let nj = min(dyn.nj, dyn.jointName.count)
        dnJointIndexByName.removeAll(keepingCapacity: true)
        dnJointIsWing = Array(repeating: false, count: max(0, dyn.nj))
        for i in 0..<nj {
            let name = dyn.jointName[i]
            dnJointIndexByName[name] = i
            dnJointIsWing[i] = name.hasPrefix("wing_") || name.hasPrefix("haltere")
        }

        // Rest-pose FK in the fly's own frame (x forward, y left, z up) — matches flyRig.ts.
        let nBody = min(dyn.nBody, min(dyn.parent.count, min(dyn.bodyPos.count, dyn.bodyQuat.count)))
        var restPos = Array(repeating: Vec3.zero, count: max(0, dyn.nBody))
        var restRot = Array(repeating: Mat3.identity, count: max(0, dyn.nBody))
        for b in 0..<nBody {
            let localR = quatToMat(dyn.bodyQuat[b])
            let p = dyn.parent[b]
            if p >= 0 && p < nBody {
                restPos[b] = restPos[p] + restRot[p] * dyn.bodyPos[b]
                restRot[b] = restRot[p] * localR
            } else {
                restPos[b] = Vec3.zero
                restRot[b] = Mat3.identity
            }
        }
        let nAxis = min(dyn.nj, min(dyn.jointBody.count, dyn.axis.count))
        var restAxis = Array(repeating: Vec3(0, 0, 1), count: max(0, dyn.nj))
        for j in 0..<nAxis {
            let b = dyn.jointBody[j]
            if b >= 0 && b < nBody {
                let a = restRot[b] * dyn.axis[j]
                let len = a.length
                restAxis[j] = len > 1e-12 ? (a / len) : Vec3(0, 0, 1)
            }
        }

        var bodyPosByName: [String: Vec3] = [:]
        for b in 0..<min(nBody, dyn.asset.bodies.count) {
            bodyPosByName[dyn.asset.bodies[b].name] = restPos[b]
        }

        @inline(__always) func gflySign(_ v: Double) -> Double { v < 0 ? -1.0 : 1.0 }

        // Exact GFly flyPose.ts cross-product axis derivation for all 6 legs.
        let legSpecs: [(id: String, left: Bool, offset: Double)] = [
            ("T1_left", true, 0), ("T2_left", true, .pi), ("T3_left", true, 0),
            ("T1_right", false, .pi), ("T2_right", false, 0), ("T3_right", false, .pi),
        ]
        dnGFlyLegs.removeAll(keepingCapacity: true)
        for spec in legSpecs {
            let id = spec.id
            guard
                let coxaPos = bodyPosByName["coxa_\(id)"],
                let femurPos = bodyPosByName["femur_\(id)"],
                let tibiaPos = bodyPosByName["tibia_\(id)"],
                let tarsusPos = bodyPosByName["tarsus_\(id)"],
                let fj = dnJointIndexByName["femur_\(id)"],
                let tj = dnJointIndexByName["tibia_\(id)"]
            else { continue }
            let clawPos = bodyPosByName["claw_\(id)"]
                ?? bodyPosByName["tarsal_claw_\(id)"]
                ?? bodyPosByName["tarsus4_\(id)"]
                ?? tarsusPos

            // Of the coxa's hinges, the one closest to vertical swings the leg fore and aft.
            let coxaJoints = (0..<nAxis).filter {
                let b = dyn.jointBody[$0]
                return b >= 0 && b < dyn.asset.bodies.count && dyn.asset.bodies[b].name == "coxa_\(id)"
            }
            guard let swingIdx = coxaJoints.max(by: { abs(restAxis[$0].z) < abs(restAxis[$1].z) }) else {
                continue
            }
            let wSwing = cross(restAxis[swingIdx], tibiaPos - coxaPos)
            let swingSign = gflySign(wSwing.x)

            let wFemur = cross(restAxis[fj], tarsusPos - femurPos)
            let femurUp = gflySign(wFemur.z)
            let femurLift = gflySign(dot(wFemur, Vec3(-tarsusPos.x, -tarsusPos.y, -tarsusPos.z)))

            let wTibia = cross(restAxis[tj], clawPos - tibiaPos)
            let tibiaLift = gflySign(dot(wTibia, coxaPos - clawPos))

            let coxaAbductIdx = dnJointIndexByName["coxa_abduct_\(id)"]
            let coxaTwistIdx = dnJointIndexByName["coxa_twist_\(id)"]
            let femurTwistIdx = dnJointIndexByName["femur_twist_\(id)"]
            let tarsusIdx = dnJointIndexByName["tarsus_\(id)"]
            var tarsusFlexSign = 1.0
            if let ti = tarsusIdx, ti < restAxis.count {
                let wTarsus = cross(restAxis[ti], clawPos - tarsusPos)
                tarsusFlexSign = gflySign(dot(wTarsus, Vec3(0, 0, -1)))
            }
            let legIndex = id.hasPrefix("T1") ? 0 : (id.hasPrefix("T2") ? 1 : 2)

            dnGFlyLegs.append(GFlyLegRig(
                id: id,
                legIndex: legIndex,
                swingIdx: swingIdx,
                swingSign: swingSign,
                coxaAbductIdx: coxaAbductIdx,
                coxaTwistIdx: coxaTwistIdx,
                femurIdx: fj,
                femurLift: femurLift,
                femurUp: femurUp,
                femurTwistIdx: femurTwistIdx,
                tibiaIdx: tj,
                tibiaLift: tibiaLift,
                tarsusIdx: tarsusIdx,
                tarsusFlexSign: tarsusFlexSign,
                offset: spec.offset,
                left: spec.left
            ))
        }

        // Exact GFly mirror rule across the body's midplane (y -> -y).
        dnMirrorSign.removeAll(keepingCapacity: true)
        for j in 0..<min(nj, restAxis.count) {
            let name = dyn.jointName[j]
            guard name.hasSuffix("_left") else { continue }
            let rName = String(name.dropLast(5)) + "_right"
            guard let rIdx = dnJointIndexByName[rName] else { continue }
            let lA = restAxis[j]
            let rA = restAxis[rIdx]
            let d = lA.x * rA.x - lA.y * rA.y + lA.z * rA.z
            dnMirrorSign[rName] = -gflySign(d)
        }

        if let yawL = dnJointIndexByName["wing_yaw_left"] {
            dnWingFwdLeft = -1.0 * gflySign(restAxis[yawL].z)
        }
    }

    private func setPairTarget(_ leftName: String, _ value: Double) {
        if let li = dnJointIndexByName[leftName] {
            dnJointTargets[li] = value
        }
        if leftName.hasSuffix("_left") {
            let rn = String(leftName.dropLast(5)) + "_right"
            if let ri = dnJointIndexByName[rn] {
                dnJointTargets[ri] = value * (dnMirrorSign[rn] ?? 1.0)
            }
        }
    }

    /// Exact port of GFly's procedural `flyPose.ts` choreography:
    /// - Cross-product joint directions read directly off the rig's rest axes
    /// - Piecewise stance/swing tripod gait (`duty = 0.58`) with differential turn
    /// - Wing unfold (`open` lerp) + figure-8 stroke + turn bank + halteres
    /// - Flight leg tuck, standing fidget, and anterior foreleg grooming
    /// - Wings/halteres snap; every other joint eases (`min(1, dt * 22)`)
    /// NeuroMechFly v2-inspired coupled-oscillator CPG + continuous state blending.
    /// - 6 tripod-coupled phase oscillators (`T1L, T2L, T3L, T1R, T2R, T3R`)
    /// - Continuous `flightBlend`, `walkBlend`, `groomBlend`, `feedBlend` (no hard cuts)
    /// - Smooth wing unfold/fold and amplitude ramping driven by filtered brain rates
    private func applyDNTripodPose(dt: Double, grooming: Bool, feeding: Bool) {
        initDNPoseIfNeeded()
        ensureDNLegCache()
        let dyn = live.dynamics
        let clampedDt = min(0.1, max(0.0, dt))
        let flying = dnFlying || dnFlightAlt > 0.025
        let airBlend = min(1.0, dnFlightAlt / 0.14)
        let speedNorm = min(1.0, max(0.0, dnSpeed / 0.24))
        let turnNorm = max(-1.0, min(1.0, dnTurnRate / 2.0))

        // Continuous state blend weights (eliminates abrupt pose snapping)
        let blendRate = min(1.0, clampedDt * 6.0)
        dnFlightBlend += ((flying ? 1.0 : 0.0) - dnFlightBlend) * blendRate
        dnWalkBlend += (((!flying && speedNorm > 0.02) ? speedNorm : 0.0) - dnWalkBlend) * blendRate
        dnGroomBlend += (((!flying && grooming) ? 1.0 : 0.0) - dnGroomBlend) * blendRate
        dnFeedBlend += (((!flying && feeding) ? 1.0 : 0.0) - dnFeedBlend) * blendRate
        let standBlend = max(0.0, 1.0 - max(dnFlightBlend, dnWalkBlend))

        // GFly wing constants (measured on flybody's rig).
        // Use 6.5 Hz visual beat so wings read smoothly at 60 FPS instead of strobing/aliasing at 16 Hz.
        let foldYaw = 1.2 + tuningFoldYaw, foldPitch = -0.52 + tuningFoldPitch, foldRoll = 0.7 + tuningFoldRoll
        let strokeMean = -0.1, strokeAmp = 1.0 * tuningStrokeAmp
        let pitchMean = -0.07, pitchAmp = 0.7, rollMean = -0.2
        let wingHz = 6.5 * tuningWingHz
        let swingFlip: Double = tuningFlipSwing ? -1.0 : 1.0
        let femurFlip: Double = tuningFlipFemur ? -1.0 : 1.0
        let tibiaFlip: Double = tuningFlipTibia ? -1.0 : 1.0

        dnWingOpen += ((flying ? 1.0 : 0.0) - dnWingOpen) * min(1.0, clampedDt * 4.8)
        if dnWingOpen > 0.001 {
            dnWingPhase += clampedDt * wingHz * 2.0 * .pi
        }

        // ---- NeuroMechFly v2 speed-adaptive CPG (wave -> tetrapod -> tripod) ---
        // Order: T1L, T2L, T3L, T1R, T2R, T3R
        let waveBias: [Double] = [4.0 * .pi / 3.0, 2.0 * .pi / 3.0, 0.0, .pi / 3.0, 5.0 * .pi / 3.0, .pi]
        let tetraBias: [Double] = [0.0, 2.0 * .pi / 3.0, 4.0 * .pi / 3.0, 2.0 * .pi / 3.0, 4.0 * .pi / 3.0, 0.0]
        let tripodBias: [Double] = [0.0, .pi, 0.0, .pi, 0.0, .pi]
        var targetBias = [Double](repeating: 0.0, count: 6)
        if speedNorm < 0.45 {
            let u = max(0.0, min(1.0, speedNorm / 0.45))
            for i in 0..<6 {
                let d = atan2(sin(tetraBias[i] - waveBias[i]), cos(tetraBias[i] - waveBias[i]))
                targetBias[i] = waveBias[i] + d * u
            }
        } else {
            let u = max(0.0, min(1.0, (speedNorm - 0.45) / 0.40))
            for i in 0..<6 {
                let d = atan2(sin(tripodBias[i] - tetraBias[i]), cos(tripodBias[i] - tetraBias[i]))
                targetBias[i] = tetraBias[i] + d * u
            }
        }

        let baseFreq = 2.0 * .pi * (1.1 + 5.2 * speedNorm) * tuningHzScale
        let coupling = 9.5
        var dPhi = [Double](repeating: baseFreq, count: 6)
        for i in 0..<6 {
            for j in 0..<6 where i != j {
                let desired = targetBias[j] - targetBias[i]
                dPhi[i] += (coupling / 5.0) * sin(dnCPGPhases[j] - dnCPGPhases[i] - desired)
            }
        }
        let ampRate = min(1.0, clampedDt * 8.0)
        for i in 0..<6 {
            dnCPGPhases[i] += dPhi[i] * clampedDt
            if dnCPGPhases[i] > 2.0 * .pi * 1000.0 {
                dnCPGPhases[i] = dnCPGPhases[i].truncatingRemainder(dividingBy: 2.0 * .pi)
            }
            let isLeft = i < 3
            let inside = (isLeft && turnNorm > 0) || (!isLeft && turnNorm < 0)
            let turnGain = inside ? (1.0 - 0.52 * abs(turnNorm)) : (1.0 + 0.16 * abs(turnNorm))
            let targetAmp = dnWalkBlend * (0.22 + 0.22 * speedNorm) * turnGain * tuningAmpScale
            dnCPGAmps[i] += (targetAmp - dnCPGAmps[i]) * ampRate
        }
        dnGaitPhase = dnCPGPhases[0]

        // Upright root pose (natural slight forward tilt while walking, gentle CoM bob)
        let bobZ = (sin(dnAnimClock * 8.0) * 0.010) * dnFlightBlend
            + (abs(sin(dnCPGPhases[0])) * 0.0045 * dnWalkBlend)
            + (sin(dnAnimClock * 2.4) * 0.0014 * standBlend)
        dyn.rootPos = Vec3(dnPos.x, dnPos.y, dnBaseZ + dnFlightAlt + bobZ)

        let bankRoll = max(-0.18, min(0.18, -dnTurnRate * 0.09 * airBlend)) * dnFlightBlend
        let pitchAngle = (0.16 * airBlend) * dnFlightBlend
            + 0.03 * dnWalkBlend
            - 0.07 * dnFeedBlend
            + 0.05 * dnGroomBlend
        let qYaw = Quat(cos(dnYaw * 0.5), 0, 0, sin(dnYaw * 0.5))
        let qPitch = Quat(cos(pitchAngle * 0.5), 0, sin(pitchAngle * 0.5), 0)
        let qRoll = Quat(cos(bankRoll * 0.5), sin(bankRoll * 0.5), 0, 0)
        dyn.rootQuat = quatMul(qYaw, quatMul(qPitch, qRoll))

        dnJointTargets.removeAll(keepingCapacity: true)

        // ---- wings and halteres --------------------------------------------
        let o = dnWingOpen
        let p = dnWingPhase
        let stroke = sin(p), rot = cos(p)
        let f = dnWingFwdLeft * (tuningFlipWingFwd ? -1.0 : 1.0)
        setPairTarget("wing_yaw_left", (-f * foldYaw) * (1.0 - o) + f * (strokeMean + strokeAmp * stroke) * o)
        setPairTarget("wing_pitch_left", foldPitch * (1.0 - o) + (pitchMean + pitchAmp * rot) * o)
        setPairTarget("wing_roll_left", foldRoll * (1.0 - o) + (rollMean + 0.2 * sin(2.0 * p)) * o)
        if o > 0.001 && turnNorm != 0 {
            let outsideName = turnNorm > 0 ? "wing_yaw_right" : "wing_yaw_left"
            if let oi = dnJointIndexByName[outsideName], let cur = dnJointTargets[oi] {
                dnJointTargets[oi] = cur * (1.0 + 0.16 * abs(turnNorm))
            }
        }
        if o > 0.001 {
            setPairTarget("haltere_left", 0.18 * sin(p + .pi))
        }

        // ---- 7-DOF legs with real NeuroMechFly v2 T1/T2/T3 specialization ---
        // Resting/stance biases derived from EPFL ball_flybody_clip.npz proportions
        let stanceSwingBias: [Double] = [0.16, 0.0, -0.18]   // T1 forward, T2 lateral, T3 swept back
        let stanceFemurCrouch: [Double] = [0.10, 0.14, 0.12]
        let stanceTibiaCrouch: [Double] = [0.12, 0.16, 0.14]
        let duty = max(0.2, min(0.9, tuningDuty))
        let t = dnAnimClock + dnFidgetSeed
        for (idx, L) in dnGFlyLegs.enumerated() {
            let ci = min(5, idx)
            let li = min(2, max(0, L.legIndex))
            var ph = dnCPGPhases[ci].truncatingRemainder(dividingBy: 2.0 * .pi)
            if ph < 0 { ph += 2.0 * .pi }
            let u = ph / (2.0 * .pi)
            let a = dnCPGAmps[ci]
            let legLiftScale: Double = li == 0 ? 1.15 : (li == 1 ? 0.92 : 1.0)
            let lift = (0.30 + 0.24 * speedNorm) * legLiftScale * tuningLiftScale * dnWalkBlend

            let walkSwing: Double
            let walkUp: Double
            let swingPhase: Double // 0 in stance, 0..1..0 in swing
            if u < duty {
                let k = u / duty
                // Smooth raised-cosine retraction across stance (eliminates sharp robotic reversals)
                walkSwing = a * cos(k * .pi)
                walkUp = 0.0
                swingPhase = 0.0
            } else {
                let k = (u - duty) / (1.0 - duty)
                walkSwing = -a * cos(k * .pi)
                let arc = sin(k * .pi)
                walkUp = arc * lift
                swingPhase = arc
            }

            let tuckFwd: Double = li == 0 ? 0.45 : (li == 2 ? -0.42 : 0.0)
            let flySwing = L.swingSign * tuckFwd * o
            let flyFemur = L.femurLift * 1.0 * o
            let flyTibia = L.tibiaLift * 0.92 * o

            let baseSwing = L.swingSign * (stanceSwingBias[li] * (1.0 - dnFlightBlend) + walkSwing * (1.0 - dnFlightBlend))
            var swing = baseSwing + flySwing * dnFlightBlend
            var femur = L.femurUp * (stanceFemurCrouch[li] * (1.0 - dnFlightBlend) + walkUp * 0.62 * (1.0 - dnFlightBlend))
                + flyFemur * dnFlightBlend
            var tibia = L.tibiaLift * (stanceTibiaCrouch[li] * (1.0 - dnFlightBlend) + walkUp * 0.85 * (1.0 - dnFlightBlend))
                + flyTibia * dnFlightBlend

            // Smooth anterior T1 grooming blend (natural brushing rhythm, zero jitter)
            if L.id == "T1_left" && dnGroomBlend > 0.005 {
                let up = 0.65 + 0.35 * abs(sin(dnAnimClock * 3.2))
                let g = dnGroomBlend
                swing = swing * (1.0 - g) + (L.swingSign * 0.48 * up) * g
                femur = femur * (1.0 - g) + (L.femurUp * (0.68 * up + 0.10 * sin(t * 7.5) * up)) * g
                tibia = tibia * (1.0 - g) + (L.tibiaLift * 1.05 * up) * g
            }

            dnJointTargets[L.swingIdx] = swingFlip * swing
            dnJointTargets[L.femurIdx] = femurFlip * femur
            dnJointTargets[L.tibiaIdx] = tibiaFlip * tibia

            // Auxiliary 7-DOF leg joints: subtle coxa/femur roll + tarsal ground grip
            if let ca = L.coxaAbductIdx {
                let sideSign: Double = L.left ? 1.0 : -1.0
                let spread = (li == 1 ? 0.08 : 0.04) * (1.0 - swingPhase) * (1.0 - dnFlightBlend)
                dnJointTargets[ca] = sideSign * (spread + 0.06 * swingPhase * dnWalkBlend)
            }
            if let ct = L.coxaTwistIdx {
                dnJointTargets[ct] = (L.left ? 1.0 : -1.0) * 0.05 * walkSwing
            }
            if let ft = L.femurTwistIdx {
                dnJointTargets[ft] = (L.left ? 1.0 : -1.0) * 0.06 * swingPhase * dnWalkBlend
            }
            if let ti = L.tarsusIdx {
                // Plantarflex slightly in stance for realistic flat footpad grip, curl softly in swing
                let tarsusAngle = (0.14 * (1.0 - dnFlightBlend) + 0.22 * swingPhase * dnWalkBlend + 0.30 * o)
                dnJointTargets[ti] = L.tarsusFlexSign * tarsusAngle
            }
        }

        // ---- antennae, head (bilateral light tracking), and abdomen -------
        let odorAmp = 1.0 + min(1.5, odorDrive * 2.2)
        setPairTarget("antenna_left", 0.15 * dnWalkBlend + 0.08 * min(1.0, odorDrive))
        setPairTarget("antenna_abduct_left", (0.08 * sin(t * 1.1 * odorAmp) + 0.04 * sin(t * 2.7)) * max(0.35, standBlend))
        if let ri = dnJointIndexByName["antenna_abduct_right"] {
            dnJointTargets[ri] = (0.08 * sin(t * 0.95 * odorAmp + 2.0)) * max(0.35, standBlend) * (dnMirrorSign["antenna_abduct_right"] ?? 1.0)
        }
        // Subtle head orientation toward brighter eye (natural phototactic gaze)
        let lightBias = max(-0.18, min(0.18, (leftEyeDrive - rightEyeDrive) * 0.85))
        if let hi = dnJointIndexByName["head_twist"] {
            dnJointTargets[hi] = lightBias + 0.06 * sin(t * 0.6) * standBlend
        }
        if let hi = dnJointIndexByName["head_abduct"] {
            dnJointTargets[hi] = (-0.14 * dnFeedBlend) + (0.03 * sin(t * 0.8 + 1.0) * standBlend)
        }
        for i in 1...4 {
            let name = (i == 1) ? "abdomen" : "abdomen_\(i)"
            if let ai = dnJointIndexByName[name] {
                dnJointTargets[ai] = 0.025 * sin(dnCPGPhases[0] * 2.0) * dnWalkBlend
                    + 0.018 * sin(t * 2.6 + Double(i) * 0.35) * standBlend
            }
        }

        // Smooth joint easing for ALL joints (including wings/halteres so takeoff/landing never teleports)
        let bodyEase = min(1.0, clampedDt * 12.0)
        let wingEase = min(1.0, clampedDt * 20.0)
        for i in 0..<min(dyn.nj, dyn.q.count) {
            let want = dnJointTargets[i] ?? 0.0
            let isWing = i < dnJointIsWing.count ? dnJointIsWing[i] : false
            let k = isWing ? wingEase : bodyEase
            let next = dyn.q[i] + (want - dyn.q[i]) * k
            let lo = i < dyn.lo.count ? dyn.lo[i] : -Double.pi
            let hi = i < dyn.hi.count ? dyn.hi[i] : Double.pi
            dyn.q[i] = max(lo, min(hi, next))
        }

        dyn.kinematics()
    }

    @objc private func tick(_ l: CADisplayLink) {
        let now = l.timestamp
        let dt = last == 0 ? 0.0 : min(0.1, now - last)
        last = now

        if running {
            if controlMode == .fullPhysics {
                live.advance(wallSeconds: dt)
            } else {
                stepDNMode(dt: dt)
            }
            sampleOdor()
            pumpCord(wallSeconds: dt)
            readGyro()
        }
        updateLooming(now: CFAbsoluteTimeGetCurrent())
        render()

        // 60 Hz publishing would rebuild the whole HUD sixty times a second.
        if now - lastPublish > 0.1 {
            lastPublish = now
            pulses &+= 1
        }
    }

    /// Pose the animal and put the cameras where they belong. Public so the
    /// screen can show the first frame before the display link ticks.
    /// The world's smell, at the animal's antennae, for this frame.
    ///
    /// Sampled here rather than inside the cord because it needs the *body*:
    /// the antennae are on the head, the head moves, and whether the animal is
    /// standing in a filament is a fact about where it is. The value is held on
    /// the cord between frames (`FlyCord.odorDrive`), which is the same cadence
    /// the organs are updated at, and it is written into the connectome every
    /// simulated millisecond by `FlyCord.update` like every other drive.
    ///
    /// The head is looked up in the mesh table the world already posed — the
    /// body model's own `head` geom, which is where the antennae are. If the
    /// body file names its head something else, `odorSamplePosition()` finds it
    /// by trying the names flybody uses, and says so when it cannot.
    /// The halteres, as the cord last reported them.
    ///
    /// The drives are computed *inside* the cord loop (once per simulated
    /// millisecond, where the body's rate is), so this only copies them out for
    /// the readout. The alternative — computing the drives here, at frame rate
    /// — would make the afferent lag depend on the display's frame rate, which
    /// is the one thing a reflex's timing must not do.
    private func readGyro() {
        guard let c = cord else { return }
        if !c.hasHaltereGroups {
            gyroNote = "no haltere afferents in this build"
        }
        gyroRateDPS = c.sensedRateDPS
        gyroDriveLeft = c.haltereLeftDrive
        gyroDriveRight = c.haltereRightDrive
    }

    private func sampleOdor() {
        if let c = cord, !c.hasOdorGroup { odorNote = "no antenna in this build" }
        guard let head = world.odorSamplePosition() else {
            odorNote = "no head part in this build to smell with"
            return
        }
        // The part the smell is read at is only worth a note when it is not the
        // usual one: a body file that names its head mesh differently is worth
        // knowing about, but "at the head" on every frame is not.
        if let part = world.odorPart, part != "head" {
            odorNote = "at the \(part)"
        }
        let t = live.simulatedMS
        odorConcentration = world.odorField.concentration(at: head, tMs: t)
        odorDrive = world.odorField.drive(at: head, tMs: t)
        cord?.odorDrive = odorDrive
    }

    func render() {
        if !worldMasksApplied {
            worldMasksApplied = true
            // Hide the fly's own 51k-tri mesh from its own eyes (categoryBitMask):
            // world = 0x1, fly = 0x2, main camera = 0x3, eye cameras = 0x1.
            for n in world.nodes {
                n.categoryBitMask = 0x2
            }
            rig.main.camera?.categoryBitMask = 0x3
            rig.left.camera?.categoryBitMask = 0x1
            rig.right.camera?.categoryBitMask = 0x1
        }
        initDNPoseIfNeeded()
        ensureDNLegCache()

        if controlMode == .fullPhysics {
            if let animal = world.scene.rootNode.childNode(withName: "animal", recursively: false) {
                animal.position = SCNVector3(0, 0, 0)
                animal.orientation = SCNVector4(0, 0, 0, 1)
            }
            world.apply(live: live)
            let c = world.centre()
            if c.x.isFinite && c.y.isFinite && c.z.isFinite {
                rig.root.position = c
            }
            rig.updateEyeCameras(bodyRot: quatToMat(live.dynamics.rootQuat))
            rig.set(azimuth: azimuth,
                    elevation: elevation,
                    distance: distance / max(0.01, liveZoom),
                    min: limits.min, max: limits.max,
                    floorZ: Double(world.floor),
                    targetZ: Double(c.z))
        } else {
            if let animal = world.scene.rootNode.childNode(withName: "animal", recursively: false) {
                animal.position = SCNVector3(0, 0, 0)
                animal.orientation = SCNVector4(0, 0, 0, 1)
            }
            world.apply(live: live)
            let c = world.centre()
            if c.x.isFinite && c.y.isFinite && c.z.isFinite {
                rig.root.position = c
            }
            rig.updateEyeCameras(bodyRot: quatToMat(live.dynamics.rootQuat))
            rig.set(azimuth: azimuth,
                    elevation: elevation,
                    distance: distance / max(0.01, liveZoom),
                    min: limits.min, max: limits.max,
                    floorZ: Double(world.floor),
                    targetZ: Double(c.z))
        }
    }

    /// Simulated seconds since the animal was stood up.
    var simulatedSeconds: Double {
        controlMode == .dnOctopus ? dnAnimClock : (live.simulatedMS / 1000)
    }
    var displayRealtime: Double {
        controlMode == .dnOctopus ? cordRealtime : live.realtime
    }

    /// The lens's height above the floor plane, in the scene's own
    /// coordinates — the number the "the camera may not go under the floor"
    /// rule is about, printed so a screenshot can be checked against it.
    var eyeHeightCM: Double {
        let d = distance / max(0.01, liveZoom)
        return Double(world.centre().z) + d * sin(elevation) - Double(world.floor)
    }
}


/// Captures the exact same outward 3D view shown in the `left eye` and
/// `right eye` panes and writes it into two tiny `.r8Unorm` luminance textures
/// so the brain's `sampleRetina` kernel genuinely sees the simulated world.
/// Fast pure-math raycaster for the fly's left and right compound eyes.
/// Replaces the 2 extra SCNRenderer 3D passes (which stalled iPhone 11 at ~1.5 Hz)
/// with direct slab-AABB + sphere raycasting against `FlyWorld.roomObstacles`.
/// Renders crisp RGB eye cards for the user while writing luminance `.r8Unorm`
/// textures directly into the connectome's `sampleRetina` Metal kernel.
final class WorldEyeCapture {
    let width = 64
    let height = 40
    private let world: FlyWorld
    private let leftTex: MTLTexture?
    private let rightTex: MTLTexture?
    private var leftRGB: [UInt8]
    private var rightRGB: [UInt8]
    private var lumaBuf: [UInt8]
    private(set) var leftImage: UIImage?
    private(set) var rightImage: UIImage?
    private(set) var leftLuminance: Float = 0.5
    private(set) var rightLuminance: Float = 0.5
    private(set) var framesCaptured: Int = 0
    private var lastCaptureTime: CFTimeInterval = 0
    private let minInterval: CFTimeInterval = 1.0 / 15.0 // 15 Hz BOTH eyes, negligible CPU cost

    init(device: MTLDevice, world: FlyWorld) {
        self.world = world
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm, width: width, height: height, mipmapped: false)
        desc.usage = [.shaderRead]
        self.leftTex = device.makeTexture(descriptor: desc)
        self.rightTex = device.makeTexture(descriptor: desc)
        self.leftRGB = [UInt8](repeating: 0, count: width * height * 4)
        self.rightRGB = [UInt8](repeating: 0, count: width * height * 4)
        self.lumaBuf = [UInt8](repeating: 0, count: width * height)
    }

    func captureIfNeeded(leftCamera: SCNNode,
                         rightCamera: SCNNode,
                         foodPos: SIMD3<Float>?,
                         loomPos: SIMD3<Float>?,
                         now: CFTimeInterval) -> (MTLTexture?, MTLTexture?) {
        guard framesCaptured == 0 || (now - lastCaptureTime >= minInterval) else {
            return (leftTex, rightTex)
        }
        lastCaptureTime = now
        if let lt = leftTex {
            let (lum, img) = raycastEye(camera: leftCamera, rgb: &leftRGB, into: lt, foodPos: foodPos, loomPos: loomPos)
            leftLuminance = lum
            leftImage = img
        }
        if let rt = rightTex {
            let (lum, img) = raycastEye(camera: rightCamera, rgb: &rightRGB, into: rt, foodPos: foodPos, loomPos: loomPos)
            rightLuminance = lum
            rightImage = img
        }
        framesCaptured &+= 1
        return (leftTex, rightTex)
    }

    private func raycastEye(camera: SCNNode,
                            rgb: inout [UInt8],
                            into tex: MTLTexture,
                            foodPos: SIMD3<Float>?,
                            loomPos: SIMD3<Float>?) -> (Float, UIImage?) {
        let m = camera.simdWorldTransform
        let origin = SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z)
        let right = simd_normalize(SIMD3<Float>(m.columns.0.x, m.columns.0.y, m.columns.0.z))
        let up = simd_normalize(SIMD3<Float>(m.columns.1.x, m.columns.1.y, m.columns.1.z))
        let fwd = simd_normalize(-SIMD3<Float>(m.columns.2.x, m.columns.2.y, m.columns.2.z))

        let aspect = Float(width) / Float(height)
        let tanHalfFov: Float = 0.85 // wide compound-eye view (~80° vertical)
        var sum = 0
        let count = width * height

        for py in 0..<height {
            let v = (1.0 - 2.0 * (Float(py) + 0.5) / Float(height)) * tanHalfFov
            let row = py * width
            for px in 0..<width {
                let u = (2.0 * (Float(px) + 0.5) / Float(width) - 1.0) * aspect * tanHalfFov
                let dir = simd_normalize(fwd + right * u + up * v)
                let hit = world.raycastRoom(origin: origin, dir: dir, maxDist: 16.0,
                                            foodPos: foodPos, loomPos: loomPos)
                let i = row + px
                let o = i * 4
                rgb[o + 0] = hit.r
                rgb[o + 1] = hit.g
                rgb[o + 2] = hit.b
                rgb[o + 3] = 255
                let y = (77 * Int(hit.r) + 150 * Int(hit.g) + 29 * Int(hit.b)) >> 8
                lumaBuf[i] = UInt8(clamping: y)
                sum += y
            }
        }

        lumaBuf.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                tex.replace(region: MTLRegionMake2D(0, 0, width, height),
                            mipmapLevel: 0,
                            withBytes: base,
                            bytesPerRow: width)
            }
        }

        let img: UIImage? = rgb.withUnsafeBytes { raw in
            guard let base = raw.baseAddress,
                  let data = CFDataCreate(nil, base.assumingMemoryBound(to: UInt8.self), width * height * 4),
                  let provider = CGDataProvider(data: data),
                  let cg = CGImage(width: width,
                                   height: height,
                                   bitsPerComponent: 8,
                                   bitsPerPixel: 32,
                                   bytesPerRow: width * 4,
                                   space: CGColorSpaceCreateDeviceRGB(),
                                   bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                   provider: provider,
                                   decode: nil,
                                   shouldInterpolate: false,
                                   intent: .defaultIntent)
            else { return nil }
            return UIImage(cgImage: cg)
        }
        return (Float(sum) / Float(count) / 255.0, img)
    }
}

// MARK: - Loading

/// Reads the three generated files off the main thread, then hands the
/// world to the screen.
struct WorldContainer: View {
    @State private var world: FlyWorld?
    /// The animal. Not called `body`: `View` already has one of those, and a
    /// stored property wins the redeclaration before the computed `body` ever
    /// gets a chance — which is a build failure, not a shadowing warning.
    @State private var animal: FlyLiveBody?
    @State private var message: String?
    @State private var started = false
    @State private var stage = "reading the model"
    let engine: BrainEngine?
    let onClose: () -> Void

    var body: some View {
        Group {
            if let w = world, let b = animal {
                WorldScreen(world: w, live: b, engine: engine, onClose: onClose)
            } else if let m = message {
                WorldUnavailableView(message: m, onClose: onClose)
            } else {
                VStack(spacing: 12) {
                    ProgressView()
                    Text(stage)
                        .font(.caption).foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color(red: 0.965, green: 0.957, blue: 0.949))
            }
        }
        .preferredColorScheme(.light)
        .task {
            guard !started else { return }
            started = true
            let r = await Task.detached(priority: .userInitiated) {
                () -> Result<(FlyWorld, FlyLiveBody), Error> in
                do {
                    let w = try FlyWorld()
                    await MainActor.run { stage = "standing the animal up" }
                    let asset = try FlyBodyAsset.loadFromBundle()
                    let b = FlyLiveBody(asset: asset)
                    b.startUp()
                    return .success((w, b))
                } catch { return .failure(error) }
            }.value
            switch r {
            case .success(let pair):
                world = pair.0
                animal = pair.1
            case .failure(let e):
                message = e.localizedDescription
            }
        }
    }
}

// MARK: - The screen

/// `PaneBand`, `BarHeight` and the height-reporting preference live in
/// LayoutBand.swift: the Map screen floats a window over the same two bars, and
/// the two screens clamp their floating windows the same way rather than each
/// keeping its own guess.
@MainActor
struct WorldScreen: View {
    @StateObject private var model: WorldModel
    /// The previous orbit event's translation, so the camera gets deltas.
    @State private var lastDrag = CGSize.zero
    @State private var leftOffset = CGSize(width: -118, height: 220)
    @State private var rightOffset = CGSize(width: 118, height: 220)
    @State private var showPanes = true
    @State private var showBrainLog = false
    /// The live pose-tuning sheet — collapsed by default so it never clutters
    /// the scene; a small slider button in the corner opens it.
    @State private var showPoseDebug = false
    /// Measured, not assumed: the bars report their own heights and the panes
    /// are confined to the gap between them.
    @State private var bars = BarHeight()
    let onClose: () -> Void

    /// The floating panes are one size, fixed here and used by everything that
    /// has to reason about where they fit.
    private static let paneSize = CGSize(width: 118, height: 92)
    private static let paneGap: CGFloat = 8

    init(world: FlyWorld, live: FlyLiveBody, engine: BrainEngine?,
         onClose: @escaping () -> Void) {
        _model = StateObject(wrappedValue: WorldModel(world: world, live: live,
                                                      engine: engine))
        self.onClose = onClose
    }

    /// The box a pane may occupy, given the screen and the two bars.
    ///
    /// The panes used to be free to go anywhere: they could be dragged onto
    /// each other, onto the readouts at the top, or under the transport at the
    /// bottom, and the result looked like a broken screen. Now each one is
    /// confined to its own half — the left pane's right edge stops at the
    /// middle and the right pane's left edge at the same line, so they cannot
    /// overlap each other — and both are confined vertically to the gap
    /// between the bars, which is measured from the bars themselves.
    private func band(_ size: CGSize) -> PaneBand {
        PaneBand.between(bars: bars, within: size,
                         pane: WorldScreen.paneSize,
                         gap: WorldScreen.paneGap,
                         split: true)
    }

    var body: some View {
        GeometryReader { geo in
            ZStack {
                // The animal, which you can orbit and pinch.
                WorldMainView(model: model)
                    .ignoresSafeArea()
                    .gesture(orbit)
                    .simultaneousGesture(pinch)

                VStack(spacing: 0) {
                    topBar
                        .padding(.horizontal, 14)
                        .padding(.top, 10)
                        .zIndex(20)
                        .reportBarHeight(top: true)

                    Spacer(minLength: 8)

                    WorldTransport(model: model)
                        .padding(.horizontal, 14)
                        .padding(.bottom, 20)
                        .reportBarHeight(top: false)
                }

                // The pose-tuning toggle: subtle, bottom-right corner,
                // collapsed by default.
                VStack {
                    Spacer()
                    HStack {
                        Spacer()
                        poseDebugToggle
                            .padding(.trailing, 14)
                            .padding(.bottom, 118)
                    }
                }
                .zIndex(30)

                if showPoseDebug {
                    VStack {
                        Spacer()
                        HStack {
                            Spacer()
                            PoseDebugSheet(model: model) {
                                withAnimation(.spring(response: 0.35, dampingFraction: 0.85)) {
                                    showPoseDebug = false
                                }
                            }
                            .padding(.trailing, 14)
                            .padding(.bottom, 168)
                        }
                    }
                    .zIndex(31)
                    .transition(.opacity.combined(with: .scale(scale: 0.92, anchor: .bottomTrailing)))
                }

                // The two flanking cameras, floating over the scene — each
                // confined to its own half of the gap between the bars.
                if showPanes {
                    DraggablePane(offset: $leftOffset, title: "LEFT EYE",
                                  band: band(geo.size), side: -1) {
                        FlyEyeWorldCard(title: "LEFT EYE",
                                        image: model.leftEyeImage,
                                        drive: model.leftEyeDrive)
                    }
                    DraggablePane(offset: $rightOffset, title: "RIGHT EYE",
                                  band: band(geo.size), side: 1) {
                        FlyEyeWorldCard(title: "RIGHT EYE",
                                        image: model.rightEyeImage,
                                        drive: model.rightEyeDrive)
                    }
                }
                if showBrainLog {
                    VStack {
                        Spacer()
                        BrainLogPanel(model: model, onClose: { showBrainLog = false })
                            .padding(.horizontal, 12)
                            .padding(.bottom, max(120, bars.bottom + 12))
                    }
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }
            }
        }
        .onPreferenceChange(BarHeightKey.self) { bars = $0 }
        .onAppear { model.start() }
        .onDisappear { model.stop() }
    }

    /// The readouts on the left, the two buttons on the right. They are one
    /// row, so they cannot overlap each other; the readouts give way first when
    /// the screen is narrow.
    private var topBar: some View {
        HStack(alignment: .top, spacing: 8) {
            WorldHUD(model: model)
            Spacer(minLength: 8)
            VStack(spacing: 8) {
                roundButton("xmark") { onClose() }
                roundButton(showPanes ? "rectangle.on.rectangle" : "rectangle") {
                    withAnimation(.spring(response: 0.35, dampingFraction: 0.8)) {
                        showPanes.toggle()
                    }
                }
                // Back to the view that frames the whole animal. A phone
                // camera you can pinch into a 3 mm fly is a camera you can get
                // lost in — IMG_2714 is a screenshot from inside the thorax —
                // and a screen with no way back is a screen that looks broken.
                roundButton("arrow.counterclockwise") {
                    withAnimation(.easeInOut(duration: 0.25)) { model.resetView() }
                }
                roundButton(showBrainLog ? "waveform.path.ecg.rectangle.fill" : "waveform.path.ecg") {
                    withAnimation(.spring(response: 0.3, dampingFraction: 0.85)) {
                        showBrainLog.toggle()
                    }
                }
            }
            // Close, panes and reset are the only things here: they never
            // shrink and never sit under a readout.
            .fixedSize()
        }
    }

    /// The tiny slider button that opens the live pose-tuning sheet.
    private var poseDebugToggle: some View {
        Button {
            withAnimation(.spring(response: 0.35, dampingFraction: 0.85)) {
                showPoseDebug.toggle()
            }
        } label: {
            Image(systemName: "slider.horizontal.3")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(showPoseDebug ? Color.white : .secondary)
                .frame(width: 32, height: 32)
                .background(showPoseDebug ? Color.indigo.opacity(0.85) : Color.black.opacity(0.28),
                            in: Circle())
        }
        .accessibilityLabel("Pose tuning")
    }

    private func roundButton(_ system: String,
                             action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: system)
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(.primary)
                .frame(width: 36, height: 36)
                .liquidGlassCircle(interactive: true)
        }
    }

    /// Drag to orbit. `translation` is the total since the gesture began, so
    /// what gets applied here is the *difference* from the previous event —
    /// see `WorldModel.orbit(dx:dy:)` for what applying the total every time
    /// did to this screen.
    private var orbit: some Gesture {
        DragGesture(minimumDistance: 4)
            .onChanged { v in
                // `v.translation` is a CGSize of CGFloats; the difference and
                // the conversion are done in one place each, so no expression
                // here is mixing Double and CGFloat.
                let dx = Double(v.translation.width - lastDrag.width)
                let dy = Double(v.translation.height - lastDrag.height)
                lastDrag = v.translation
                model.orbit(dx: dx, dy: dy)
            }
            .onEnded { _ in lastDrag = .zero }
    }

    /// Pinch to zoom. The magnification is an absolute multiplier for the
    /// gesture, so it drives `liveZoom` while the fingers are down and is
    /// committed into `distance` once, on the way up.
    private var pinch: some Gesture {
        MagnificationGesture()
            .onChanged { v in model.liveZoom = Double(v) }
            .onEnded { v in
                model.zoom(by: Double(v))
                model.liveZoom = 1.0
            }
    }
}

// MARK: - Scene views

/// An SCNView on the shared scene. It renders on SceneKit's own clock, so it
/// shows whatever pose the model last wrote — there is nothing to keep in
/// step.
struct SideSceneView: UIViewRepresentable {
    let scene: SCNScene
    let pointOfView: SCNNode

    func makeUIView(context: Context) -> SCNView {
        let v = SCNView()
        v.scene = scene
        v.pointOfView = pointOfView
        v.allowsCameraControl = false
        v.isUserInteractionEnabled = false
        v.preferredFramesPerSecond = 15
        v.antialiasingMode = .none
        v.autoenablesDefaultLighting = false
        v.backgroundColor = UIColor(red: 0.965, green: 0.957, blue: 0.949,
                                    alpha: 1)
        return v
    }

    func updateUIView(_ v: SCNView, context: Context) {
        if v.scene !== scene { v.scene = scene }
        if v.pointOfView !== pointOfView { v.pointOfView = pointOfView }
    }
}

struct WorldMainView: UIViewRepresentable {
    @ObservedObject var model: WorldModel

    func makeUIView(context: Context) -> SCNView {
        let v = SCNView()
        v.scene = model.world.scene
        v.pointOfView = model.rig.main
        v.allowsCameraControl = false      // the gestures are ours, so the
                                           // camera can keep following the
                                           // animal while you steer it
        v.preferredFramesPerSecond = 60
        v.antialiasingMode = .none
        v.autoenablesDefaultLighting = false
        v.backgroundColor = UIColor(red: 0.965, green: 0.957, blue: 0.949,
                                    alpha: 1)
        return v
    }

    func updateUIView(_ v: SCNView, context: Context) {
        if v.scene !== model.world.scene { v.scene = model.world.scene }
        if v.pointOfView !== model.rig.main { v.pointOfView = model.rig.main }
    }
}

// MARK: - Live pose tuning (debug)

/// The collapsible live tuner. Every control is bound straight to the
/// WorldModel's tuning properties, which `applyDNTripodPose()` reads on each
/// frame — changes take effect immediately, on a real device, with no
/// rebuild. Collapse it (slider button, bottom-right) and it is invisible.
struct PoseDebugSheet: View {
    @ObservedObject var model: WorldModel
    let onClose: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "slider.horizontal.3")
                    .font(.system(size: 10, weight: .semibold))
                Text("POSE TUNING")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                Spacer(minLength: 4)
                Button(action: onClose) {
                    Image(systemName: "xmark")
                        .font(.system(size: 11, weight: .bold))
                }
                .buttonStyle(.plain)
            }
            .foregroundStyle(.white.opacity(0.9))

            // Mode preview — force one behaviour while Auto stays brain-driven.
            Picker("mode", selection: $model.posePreview) {
                ForEach(PosePreviewMode.allCases, id: \.self) { m in
                    Text(m.rawValue).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            sectionLabel("WALKING")
            sliderRow("duty (stance)", $model.tuningDuty, 0.35...0.75, "%.2f")
            sliderRow("amp ×", $model.tuningAmpScale, 0.4...1.8)
            sliderRow("lift ×", $model.tuningLiftScale, 0.4...1.8)
            sliderRow("CPG Hz ×", $model.tuningHzScale, 0.5...2.0)

            sectionLabel("WINGS")
            sliderRow("fold yaw Δ (rad)", $model.tuningFoldYaw, -1.2...1.2)
            sliderRow("fold pitch Δ (rad)", $model.tuningFoldPitch, -1.2...1.2)
            sliderRow("fold roll Δ (rad)", $model.tuningFoldRoll, -1.2...1.2)
            sliderRow("stroke ×", $model.tuningStrokeAmp, 0.2...2.0)
            sliderRow("wing Hz ×", $model.tuningWingHz, 0.2...2.0)

            sectionLabel("SIGN FLIPS")
            HStack(spacing: 10) {
                flipToggle("swing", $model.tuningFlipSwing)
                flipToggle("femur", $model.tuningFlipFemur)
                flipToggle("tibia", $model.tuningFlipTibia)
                flipToggle("wing fwd", $model.tuningFlipWingFwd)
            }

            HStack(spacing: 8) {
                Button {
                    model.copyPoseTuning()
                } label: {
                    Label(model.poseCopied ? "copied ✓" : "copy values",
                          systemImage: model.poseCopied ? "checkmark" : "doc.on.doc")
                        .font(.system(size: 10, weight: .semibold))
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(.indigo)
                .controlSize(.small)

                Button("reset") { model.resetPoseTuning() }
                    .font(.system(size: 10, weight: .semibold))
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
        }
        .padding(10)
        .frame(width: 252)
        .frame(maxHeight: 470)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous)
            .stroke(Color.white.opacity(0.22), lineWidth: 1))
        .shadow(color: .black.opacity(0.4), radius: 12, y: 6)
    }

    @ViewBuilder
    private func sectionLabel(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 8, weight: .bold, design: .monospaced))
            .foregroundStyle(.white.opacity(0.55))
            .padding(.top, 2)
    }

    @ViewBuilder
    private func sliderRow(_ label: String, _ value: Binding<Double>,
                           _ range: ClosedRange<Double>, _ fmt: String = "%.2f") -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 4) {
                Text(label)
                    .font(.system(size: 9, weight: .medium))
                    .foregroundStyle(.white.opacity(0.85))
                Spacer(minLength: 4)
                Text(String(format: fmt, value.wrappedValue))
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.6))
            }
            Slider(value: value, in: range)
                .tint(.indigo)
        }
    }

    @ViewBuilder
    private func flipToggle(_ label: String, _ value: Binding<Bool>) -> some View {
        Toggle(isOn: value) {
            Text(label)
                .font(.system(size: 9, weight: .medium))
        }
        .toggleStyle(.button)
        .controlSize(.mini)
        .tint(value.wrappedValue ? .orange : .secondary)
    }
}

// MARK: - Floating panes

/// Unified eye card matching the Brain screen's `FLY EYE` preview UI:
/// displays the shared `WorldEyeCapture` image (with the fly's own mesh hidden)
/// beneath the same `OmmatidiaOverlay` and `DriveMeter` from `CameraPreview.swift`.
struct FlyEyeWorldCard: View {
    let title: String
    let image: UIImage?
    let drive: Double

    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                Color.black.opacity(0.88)
                if let ui = image {
                    Image(uiImage: ui)
                        .resizable()
                        .interpolation(.high)
                        .scaledToFill()
                } else {
                    ProgressView()
                        .tint(.white.opacity(0.6))
                        .scaleEffect(0.75)
                }
                OmmatidiaOverlay()
                    .allowsHitTesting(false)
            }
            .frame(width: 134, height: 84)
            .clipped()

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 4) {
                    Circle()
                        .fill(image != nil ? Color.green : Color.orange)
                        .frame(width: 5, height: 5)
                    Text(image != nil ? title : "waiting…")
                        .font(.system(size: 8, weight: .bold, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.9))
                    Spacer()
                    Text(String(format: "%.2f", drive))
                        .font(.system(size: 7.5, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.65))
                }
                DriveMeter(value: Float(drive), maximum: 1.0)
                    .frame(height: 3.5)
                Text("photoreceptor drive")
                    .font(.system(size: 7))
                    .foregroundStyle(.white.opacity(0.45))
            }
            .padding(.horizontal, 7)
            .padding(.vertical, 5)
            .frame(width: 134, height: 34)
            .background(Color.black.opacity(0.78))
        }
    }
}

struct DraggablePane<Content: View>: View {
    @Binding var offset: CGSize
    let title: String
    /// Where this pane is allowed to be, and which side of the middle it
    /// belongs to.
    let band: PaneBand
    let side: Double
    let content: Content
    @State private var settled = CGSize.zero

    init(offset: Binding<CGSize>, title: String, band: PaneBand, side: Double,
         @ViewBuilder content: () -> Content) {
        _offset = offset
        self.title = title
        self.band = band
        self.side = side
        self.content = content()
    }

    private func clamp(_ o: CGSize) -> CGSize { band.clamp(o, side: side) }

    var body: some View {
        content
            .frame(width: 134, height: 118)
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(Color.white.opacity(0.22), lineWidth: 1))
            .shadow(color: .black.opacity(0.38), radius: 10, y: 4)
            .contentShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .offset(offset)
        .gesture(
            DragGesture()
                .onChanged { g in
                    offset = clamp(CGSize(width: settled.width
                                                   + g.translation.width,
                                          height: settled.height
                                                   + g.translation.height))
                }
                .onEnded { _ in settled = offset }
        )
        .onAppear {
            offset = clamp(offset)
            settled = offset
        }
        // The band changes when the bars do — a rotation, or a larger text
        // size — and a pane sitting where the band used to be would be sitting
        // on a readout. It goes back inside.
        .onChange(of: band) { _ in
            offset = clamp(offset)
            settled = offset
        }
    }
}

// MARK: - HUD and transport

struct WorldHUD: View {
    @ObservedObject var model: WorldModel
    @State private var expanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: expanded ? 4 : 0) {
            Button {
                withAnimation(.spring(response: 0.32, dampingFraction: 0.82)) {
                    expanded.toggle()
                }
            } label: {
                HStack(spacing: 6) {
                    Circle()
                        .fill(model.running ? Color.green : Color.secondary)
                        .frame(width: 7, height: 7)
                    Text("\(model.dnStateLabel) · \(BuildStamp.short)")
                        .font(.system(size: 11, weight: .semibold))
                        .monospacedDigit()
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Spacer(minLength: 4)
                    Image(systemName: expanded ? "chevron.up" : "chevron.down")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 3)
                .padding(.horizontal, 2)
                .frame(width: expanded ? nil : 216, alignment: .leading)
                .foregroundStyle(.primary)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .contentShape(Capsule())

            if expanded {
            VStack(alignment: .leading, spacing: 2) {
            // The build number rides on this line because this screen is the
            // one being looked at when the question is "is this the new
            // build?" — see `BuildStamp` in ContentView.swift.
            Text("the fly, running on this phone · \(BuildStamp.short)")
                .font(.system(size: 12, weight: .semibold))
                .lineLimit(1)
            line(String(format: "feet %d/6 · COM z %+.4f cm · %d contacts",
                        model.live.feetDown, model.live.centreHeight,
                        model.live.contacts)
                 + (model.live.solverRecoveries > 0
                    ? " · recovered \(model.live.solverRecoveries)" : ""))
            line("\(model.world.meshCount) meshes · "
                 + "\(model.world.faceCount) triangles · 102 joints")
            // The loop, in one line: what the pools are doing, and how fast the
            // connectome that owns them is actually running on this device.
            Text(model.cordLine)
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .minimumScaleFactor(0.7)
            // The smell, and the fact that it is a *place*: the number is the
            // concentration at the antennae right now, which rises and falls as
            // filaments of the plume pass the animal. It is on the HUD rather
            // than in a panel because the first question about an odor field is
            // "is it doing anything" and the second is "where is it".
            line(String(format: "odor %.3f at the antennae · drive %.2f%@",
                        model.odorConcentration, model.odorDrive,
                        model.odorNote.isEmpty ? "" : " · \(model.odorNote)"))
            line(model.eyeVisionLine)
            if !model.worldActionLine.isEmpty {
                line(model.worldActionLine)
            }
            // The wings: what the flight muscles are being driven at, what
            // stroke that buys, and what the air gives back. `lift/weight` is
            // the number the animal is judged on — it has to be able to carry
            // itself — and the yaw moment is printed because a fly that turns
            // without a difference between its wings is a fly that is not
            // turning with its wings.
            line(String(format: "wings stroke L %.0f° R %.0f° · lift/weight %.2f · "
                        + "yaw %+.4f dyn·cm · drag %.2f dyn",
                        model.live.wingBeat.amplitudeLeftDeg,
                        model.live.wingBeat.amplitudeRightDeg,
                        model.live.liftOverWeight,
                        model.live.wingBeat.yawMomentDynCM,
                        model.live.wingBeat.dragCostDyn))
            // The halteres: what the body is doing, as the pair senses it, and
            // what that became. Yaw is the third number because it is the one a
            // walking fly turns with; the two drives are printed separately
            // because their *difference* is the signal and their *sum* is the
            // other axis (docs/ASSUMPTIONS.md #30-#33).
            line(String(format: "gyro roll %+.0f pitch %+.0f yaw %+.0f deg/s · "
                        + "halteres %.2f/%.2f (L-R %+.2f)%@",
                        model.gyroRateDPS.x, model.gyroRateDPS.y, model.gyroRateDPS.z,
                        model.gyroDriveLeft, model.gyroDriveRight,
                        model.gyroDriveLeft - model.gyroDriveRight,
                        model.gyroNote.isEmpty ? "" : " · \(model.gyroNote)"))
            // The camera, on the HUD, because a screenshot of a broken view is
            // only worth something if it says where the camera was. `eye z` is
            // the lens's height above the floor and `tilt floor` is how far
            // below horizontal the floor lets it go here: if the first ever
            // goes below the second, the floor rule has a hole in it — and the
            // grey/white flip in uploads/IMG_2715.png is what that hole looks
            // like from the outside.
            line(String(format: "cam az %+.2f el %+.2f rad (%+.0f°) %.3f cm · "
                        + "eye z %+.3f · floor %+.3f · tilt floor %+.0f°%@",
                        model.azimuth, model.elevation,
                        model.elevation * 180 / .pi,
                        model.distance / max(0.01, model.liveZoom),
                        model.eyeHeightCM, Double(model.world.floor),
                        model.tiltBand().belowHorizonDeg,
                        model.liveZoom > 1.001 || model.liveZoom < 0.999
                            ? " (pinching)" : ""))
            // The per-pool readout: the loudest three, and the window the rates
            // came from. Never more than one line, so it cannot collide with
            // anything below it.
            Text(model.cordDetail)
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .minimumScaleFactor(0.7)
            if model.cord != nil {
                Text(String(format: "cord %d updates · %.2f× real time",
                            model.live.cordUpdates, model.cordRealtime))
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            } else {
                Text("muscle tone only — no cord attached")
                    .font(.system(size: 9))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
        // The readouts give way before they push the buttons, and never
        // overlap them: they are one row, and the text scales down inside it
        // (no layout priority — priority here would let the card push the
        // buttons off the edge on a narrow phone).
        .lineLimit(1)
        .minimumScaleFactor(0.72)
        .foregroundStyle(.primary)
            .padding(.top, 2)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, expanded ? 9 : 7)
        .liquidGlassRounded(expanded ? 16 : 22, interactive: true)
    }

    private func line(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 9))
            .foregroundStyle(.secondary)
            .lineLimit(1)
    }
}

struct WorldTransport: View {
    @ObservedObject var model: WorldModel

    var body: some View {
        VStack(spacing: 8) {
            // Row 1: playback + time + speed
            HStack(spacing: 10) {
                Button { model.running.toggle() } label: {
                    Image(systemName: model.running ? "pause.fill" : "play.fill")
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.bordered)
                .fixedSize()

                Text(String(format: "%.1f s", model.simulatedSeconds))
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .monospacedDigit()
                    .lineLimit(1)
                    .fixedSize()

                Text(String(format: "%.2f×", model.displayRealtime))
                    .font(.system(size: 11, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .fixedSize()

                Spacer(minLength: 4)
            }

            // Row 2: environment stimuli only (fly decides walking / grooming / flight on its own)
            HStack(spacing: 8) {
                Button { model.dropFood() } label: {
                    Label("วางอาหาร", systemImage: "leaf.fill")
                        .font(.system(size: 12, weight: .semibold))
                        .lineLimit(1)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 2)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button { model.throwObject() } label: {
                    Label("โยนวัตถุ", systemImage: "circle.fill")
                        .font(.system(size: 12, weight: .semibold))
                        .lineLimit(1)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 2)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .liquidGlassRounded(22)
    }
}

// MARK: - When the world has not been built yet

struct WorldUnavailableView: View {
    let message: String
    let onClose: () -> Void

    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: "globe.desk")
                .font(.largeTitle)
                .foregroundStyle(.secondary)
            Text("No world yet").font(.headline)
            Text(message)
                .font(.caption)
                .multilineTextAlignment(.center)
                .foregroundStyle(.secondary)
                .padding(.horizontal, 36)
            Button("Close", action: onClose).buttonStyle(.bordered)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(red: 0.965, green: 0.957, blue: 0.949))
        .padding()
    }
}


// MARK: - Live Brain Telemetry & Log Panel

struct BrainLogPanel: View {
    @ObservedObject var model: WorldModel
    let onClose: () -> Void
    @State private var copied = false

    private func stateColor(_ code: Int) -> Color {
        switch code {
        case 1: return .green
        case 2: return .orange
        case 3: return .yellow
        case 4: return .blue
        default: return Color.gray.opacity(0.45)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: "waveform.path.ecg")
                    .font(.caption.bold())
                Text("Brain Log")
                    .font(.caption.bold())
                Spacer()
                Button(action: {
                    UIPasteboard.general.string = model.exportBrainLog()
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
                }) {
                    Text(copied ? "Copied" : "Copy Log")
                        .font(.caption2.bold())
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color.blue.opacity(0.16), in: Capsule())
                }
                Button(action: onClose) {
                    Image(systemName: "xmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            // State timeline strip (shows immediately whether states chatter or hold steady)
            HStack(spacing: 1) {
                ForEach(Array(model.dnTelemetry.enumerated()), id: \.offset) { _, s in
                    Rectangle()
                        .fill(stateColor(s.state))
                        .frame(height: 8)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .clipShape(RoundedRectangle(cornerRadius: 3))

            // Sparkline graphs with hysteresis enter/exit lines
            sparkRow(title: "Leg L/R Δ", minV: -2, maxV: 6, threshA: 0.24, threshB: 0.10,
                     valuesA: model.dnTelemetry.map { $0.legL }, colorA: .teal,
                     valuesB: model.dnTelemetry.map { $0.legR }, colorB: .green)
            sparkRow(title: "Wing Δ", minV: -1, maxV: 5, threshA: 2.8, threshB: 0.7,
                     valuesA: model.dnTelemetry.map { $0.wing }, colorA: .blue,
                     valuesB: nil, colorB: .clear)
            sparkRow(title: "Front T1", minV: -2, maxV: 4, threshA: 1.8, threshB: 0.8,
                     valuesA: model.dnTelemetry.map { $0.frontBias }, colorA: .orange,
                     valuesB: nil, colorB: .clear)

            // Compact live metrics
            if let last = model.dnTelemetry.last {
                Text(String(format: "desc %.1fHz · odor %.2f · eye L%.2f R%.2f",
                            last.descHz, last.odor, model.leftEyeDrive, model.rightEyeDrive))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }

            // Recent event log (state transitions, food, throw, obstacle hits)
            VStack(alignment: .leading, spacing: 1) {
                ForEach(Array(model.dnEventLog.suffix(5).enumerated()), id: \.offset) { _, line in
                    Text(line)
                        .font(.system(size: 9.5, design: .monospaced))
                        .lineLimit(1)
                        .foregroundStyle(.primary.opacity(0.85))
                }
            }
        }
        .padding(10)
        .frame(maxWidth: 320)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color.black.opacity(0.08), lineWidth: 1))
    }

    private func sparkRow(title: String, minV: Double, maxV: Double,
                          threshA: Double, threshB: Double,
                          valuesA: [Double], colorA: Color,
                          valuesB: [Double]?, colorB: Color) -> some View {
        HStack(spacing: 6) {
            Text(title)
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .frame(width: 54, alignment: .leading)
            Canvas { ctx, size in
                let span = max(0.001, maxV - minV)
                func yFor(_ v: Double) -> CGFloat {
                    let cl = max(minV, min(maxV, v))
                    return size.height * (1.0 - CGFloat((cl - minV) / span))
                }
                // Enter / exit hysteresis guide lines
                var guide = Path()
                guide.move(to: CGPoint(x: 0, y: yFor(threshA)))
                guide.addLine(to: CGPoint(x: size.width, y: yFor(threshA)))
                guide.move(to: CGPoint(x: 0, y: yFor(threshB)))
                guide.addLine(to: CGPoint(x: size.width, y: yFor(threshB)))
                ctx.stroke(guide, with: .color(.gray.opacity(0.45)),
                           style: StrokeStyle(lineWidth: 0.7, dash: [3, 3]))

                func strokeLine(_ vals: [Double], _ col: Color) {
                    guard vals.count > 1 else { return }
                    var p = Path()
                    for (i, v) in vals.enumerated() {
                        let x = size.width * CGFloat(i) / CGFloat(max(1, vals.count - 1))
                        let y = yFor(v)
                        if i == 0 { p.move(to: CGPoint(x: x, y: y)) }
                        else { p.addLine(to: CGPoint(x: x, y: y)) }
                    }
                    ctx.stroke(p, with: .color(col), lineWidth: 1.5)
                }
                strokeLine(valuesA, colorA)
                if let vb = valuesB { strokeLine(vb, colorB) }
            }
            .frame(height: 22)
            .background(Color.black.opacity(0.04), in: RoundedRectangle(cornerRadius: 4))
        }
    }
}
