//
//  FlyCord.swift
//  The closed loop, on the phone.
//
//      sense organ ──> sensory neurons ──> the connectome ──> motor pools
//            ^                                                    │
//            │                                                    v
//        the joint <── muscles <── excitation <── the balance of the pools
//
//  Every arrow of that is a thing this file does, and none of them is a
//  behaviour. There is no gait here, no state machine, no "walk" command and no
//  schedule: the cord is handed what the body's organs would report, it asks the
//  running connectome how fast each motor pool is firing, and it turns those
//  two facts into the excitation of the muscles that move the joints. If the
//  animal does nothing, that is the result — docs/banc_simulation.json measures
//  that 79.7% of these cells never fire at the operating point, and a cord that
//  is mostly silent is what a connectome looks like when nobody is telling it
//  what to do.
//
//  It is the port of `tools/step3_closedloop.py` and `tools/step4_world.py`,
//  which is where the law comes from. Every constant below is either read out of
//  the body asset (the joint's own rest angle and range, the pool's own sign, as
//  measured on the assembled animal) or is one of the declared assumptions in
//  docs/ASSUMPTIONS.md, named in the comment next to it.
//
//  Nothing here talks to Metal. `FlyCordRateSource` is the whole of what it
//  needs from the connectome, which is what lets the loop be tested on its own —
//  see FlyCordTests.
//

import Foundation

// MARK: - What the cord needs from the connectome

/// The connectome, as far as the loop is concerned: how fast a named population
/// is firing, and a way to drive another one. `SimulationEngine` satisfies this
/// directly; a stub satisfies it in the tests.
protocol FlyCordRateSource: AnyObject {
    /// Is this group in the connectome the app loaded?
    ///
    /// The loop asks before it uses a name, because a group that is missing
    /// reads as 0 Hz, and 0 Hz is indistinguishable from a pool that is simply
    /// quiet — the one failure mode this project refuses to hide.
    func hasGroup(_ name: String) -> Bool
    /// Smoothed firing rate of a named population, Hz.
    func poolRate(_ name: String) -> Double
    /// Drive a named population: a current, in threshold units. Called once per
    /// cord update — with what an organ is reporting for an `organ:` group, and
    /// with the brain's tone for the descending group.
    func setGroupDrive(_ name: String, _ value: Double)
}

// MARK: - The constants the loop has to choose

/// Everything here is a modelling choice, and every one of them is an entry in
/// docs/ASSUMPTIONS.md with the test that would catch it being wrong. The
/// bodies of the entries name the same numbers.
struct FlyCordSettings {
    /// The descending tone a standing fly's brain holds its cord at, in
    /// threshold units. Assumption #5: below 2.0 the motor pools are silent,
    /// above 3.0 they saturate, and 2.5 is where both antagonists of a joint are
    /// active together, as they are in a standing leg.
    var tone: Double = 2.5
    /// A real femoral chordotonal organ is range-fractionated: it spans its
    /// working range over part of the joint's anatomical range, not all of it.
    /// κ = 1 is the whole range. Assumption #11, swept at 1/4/16.
    var kappa: Double = 1.0
    /// +1: flexion stretches the organ, which silences it (published polarity,
    /// FeCO). Reversing it reverses the reflex — that is the control experiment
    /// in step 3, and it is why the sign is a setting rather than a comment.
    var polarity: Double = 1.0
    /// Fusion time of an insect skeletal muscle: a joint cannot follow
    /// individual spikes, so a pool's rate is filtered before it becomes an
    /// excitation. Assumption #7.
    var tauMuscleMs: Double = 60.0
    /// Excitation per unit of balance, in the app's [-1, 1] muscle units.
    ///
    /// This is the one number the Python experiments did not have to choose,
    /// because there the command was a joint *angle* and the span of the joint
    /// did the scaling. Here the actuator is a force pair, so the balance
    /// (which is dimensionless and in [-1, 1]) has to be turned into an
    /// excitation. Assumption #24: 0.5 means a pool pair that swings from all
    /// one side to all the other moves the excitation by its full range, and
    /// half of that at the midpoint. It is swept on the phone by the same
    /// argument the sweep would make: the closed-loop tests assert the command
    /// stays inside the muscle's range and that silence gives the stance back.
    var gain: Double = 0.5
    /// How long the balance is measured for before the loop is allowed to use
    /// it, in simulated milliseconds. Step 3 measured `b_ref` by running the
    /// cord at the stance with the organs clamped (assumption #10's method);
    /// this is the same measurement, done on the device, so the reference is the
    /// one *this* connectome and *this* body agree on.
    var calibrateMs: Double = 300.0
    /// Which organs are wired up. All three by default; a single-channel run is
    /// how step 3 showed which one does the work.
    ///
    /// The third channel is item 12's: the leg's tactile hairs
    /// (`organ:<seg>_<side>:tactile`, 481–604 cells per leg). It is safe to
    /// leave on at rest for a reason that is arithmetic rather than a hope: a
    /// foot in contact drives the organ at exactly `tone` (its adapted response
    /// is 1), which is the value the calibration phase holds every organ at, so
    /// a standing animal is the same fixed point with the channel on or off.
    /// `FlyCordTests` asserts that, and the burst and the drop are what the
    /// channel exists for.
    var channels: Set<String> = ["chordotonal", "campaniform", "tactile"]
    /// A tarsus counts as touching when the force under it exceeds this
    /// fraction of the load that leg carries standing — the load the
    /// calibration phase already measured per leg. The penalty contact has no
    /// on/off, so a threshold has to be chosen, and it is chosen as a *fraction
    /// of the animal's own stance* rather than as a force in dyn.
    /// Assumption #41.
    var touchContactFraction: Double = 0.05
    /// Contact below `fraction × hysteresis` of the standing load to release.
    /// A foot resting exactly at the contact boundary would otherwise flicker
    /// across the threshold every millisecond, and every flicker is an onset —
    /// i.e. a burst of touch spikes that the animal never received.
    /// Assumption #41.
    var touchHysteresis: Double = 0.5
    /// The response at contact onset, in units of the adapted (standing) one:
    /// a trichoid sensillum is phasic-tonic, so touching down is a burst that
    /// decays while the foot rests. Assumption #42.
    var touchPeak: Double = 2.0
    /// How fast that burst decays to the adapted level, and how fast the
    /// response falls when the foot leaves the floor: one mechanical event,
    /// reversed. Assumption #42.
    var touchAdaptMs: Double = 30.0
    /// The population that carries the brain's tone into the cord, by the name
    /// the shipped connectome gives it — `build/flybanc_meta.json` lists
    /// `descending` with 1,316 cells. Assumption #5 is about *this* group: the
    /// tone is the brain's, and the cord hears it the way the reference sends
    /// it (`tools/step3_closedloop.py`: `drivers = [(self.desc, self.args.desc,
    /// 0, ms)]`, injected on every millisecond of every mode).
    var descendingGroup: String = "descending"
    /// The population that smells: BANC's own annotation of the olfactory
    /// receptor neurons (`cell_function == "olfactory"`, 3,000 cells), packed
    /// by `tools/build_banc.py`. `tools/odor_field.py --gate` fails CI if it
    /// is missing, because a missing group and a silent one look the same.
    var odorGroup: String = "sensory_olfactory"
    /// The two populations that feel the halteres: BANC annotates them by side
    /// (216 and 212 cells) and 57 of their targets are shared, which is what
    /// makes the pair's *difference* a yaw signal and its *sum* a pitch signal
    /// (`tools/haltere_gyro.py` measures both; docs/ASSUMPTIONS.md #30-#33).
    var haltereLeftGroup: String = "sensory_haltere_left"
    var haltereRightGroup: String = "sensory_haltere_right"
    /// The four pools that move the wings (item 6): the two power pools, which
    /// carry the flight tone, and the two steering pools, whose *rate*
    /// difference opens one stroke and closes the other. BANC annotates all
    /// four by side and name (12 cells each), and the wing steering motor
    /// neurons are among the haltere afferents' direct targets (item 7 measured
    /// 10 and 8 synapses) — so a turn reaches the wings through the cord's own
    /// wiring, with no controller of ours in between.
    var wingGroups: [String] = ["motor_wing_power_left", "motor_wing_power_right",
                                "motor_wing_steering_left", "motor_wing_steering_right"]
}

// MARK: - The loop

final class FlyCord {

    /// Which phase the loop is in. `calibrating` is not a behaviour — it is the
    /// measurement of `b_ref`, and the organs are held at their standing value
    /// while it runs, exactly as step 3's `mode="clamped"` does.
    enum Phase: Equatable {
        case calibrating
        case running
    }

    /// A muscle pool on one leg: where its spikes are read, which joint it
    /// moves, and which way.
    struct Pool {
        let name: String        // "tibia flexor" — the animal's own vocabulary
        let group: String       // "pool:T1_left:tibia_flexor"
        let hinge: Int          // index into the body asset's hinge list
        let sign: Double        // +1 opens the joint's qpos, -1 closes it
        let neurons: Int        // how many motor neurons the pool has
    }

    /// One leg's sense organs, as the body can report them.
    struct Organ {
        let kind: String        // "chordotonal" | "campaniform" | "tactile"
        let group: String       // "organ:T1_left:chordotonal"
        let leg: String         // "T1_left"
        let hinge: Int          // the knee the chordotonal organ spans
        let rest: Double        // its angle while standing
        let halfSpan: Double    // half its anatomical range
    }

    let settings: FlyCordSettings

    private(set) var pools: [Pool] = []
    private(set) var organs: [Organ] = []
    /// Hinges the pools land on — the only joints this loop commands. Every
    /// other joint keeps the muscle tone the animal was measured holding.
    private(set) var drivenHinges: [Int] = []
    /// The group names the connectome does not have, if any. Non-empty means
    /// part of the loop is not connected, and the HUD says so.
    private(set) var missingGroups: [String] = []

    /// The connectome the rates come from and the drives go to.
    ///
    /// Held **strongly**, and that is a bug fix rather than a style choice. It
    /// used to be `weak`, and the Body screen builds the source as a *local*
    /// (`WorldView.attachCord`: `let source = SimulationRateSource(...)`) which
    /// nothing else retains — so ARC released it the moment that function
    /// returned, and every `source?…` in this file became a no-op for the rest
    /// of the animal's life. The brain's tone never reached the descending
    /// cells, the organs were never driven, and every pool rate read 0 Hz.
    ///
    /// On the phone that is indistinguishable from a quiet connectome, and it
    /// is exactly what `IMG_2714` shows:
    ///
    ///     0/42 pools · 0.0 Hz · desc 0.0 Hz (tone 2.5) · organs 0.0 Hz
    ///     over 4569 ms · net 212543 spk/s · groups 114/42622 · spikes 393 (pools 15)
    ///
    /// The `tone 2.5` is what the cord *meant* to send, and the GPU's own tally
    /// in the same line says the pools are spiking (`pools 15`) — so nothing on
    /// that screen was silent except this reference. The type now makes the
    /// state unrepresentable: a cord cannot be built without a rate source, and
    /// `Pool`, `Organ` and `missingGroups` are still resolved against it in
    /// `init`, which is where the "42 pools named, none missing" line came from
    /// while every rate was zero.
    private let source: FlyCordRateSource

    // -- state ---------------------------------------------------------------

    /// Muscle activation per pool, Hz, filtered with τ — the muscle, not the
    /// spike train.
    private(set) var activation: [Double] = []
    /// The balance of each driven hinge: up / (up + down) over its pools.
    private(set) var balance: [Double] = []
    /// The balance the animal holds its stance at, measured in phase
    /// `calibrating`. Step 3's `b_ref`.
    private(set) var reference: [Double] = []
    private(set) var phase: Phase = .calibrating
    /// The excitation offsets handed out last, in hinge order — what the muscles
    /// are being told beyond the tone.
    private(set) var offset: [Double] = []
    /// What each organ is reporting, for the HUD and the tests.
    private(set) var organDrive: [String: Double] = [:]
    /// The tone last put on the descending population — the brain's own input to
    /// the cord, kept so the HUD and the tests can see it rather than infer it.
    private(set) var descendingDrive: Double = 0
    /// The current last put on the antenna. Unlike the tone this one does not
    /// come from the brain: it comes from the *world*, sampled where the head
    /// is, and it is the only input the cord has that is not the body talking
    /// to itself. `WorldModel` samples `OdorField` and sets it here.
    var odorDrive: Double = 0
    /// What the gyro last put on each haltere population, for the readout.
    private(set) var haltereLeftDrive: Double = 0
    private(set) var haltereRightDrive: Double = 0
    /// Whether the connectome has the odor group at all, so a screen can say
    /// "there is no antenna in this build" rather than showing a silent zero.
    private(set) var hasOdorGroup = false
    /// The gyro: the body's own angular velocity, through the pair's measured
    /// sensitivity axes, onto the two afferent groups. Set from the world's
    /// `haltere` block (`WorldView.attachCord`), so the app does not keep a
    /// second copy of geometry the tool measures.
    var gyro = HaltereGyro()
    /// The wings: the rate-to-stroke map, and the names it reads the pools by.
    var wings = WingAero()
    /// A steering command the *screen* can put on the wing steering pools, in
    /// tone units, added to the left and subtracted from the right. Default 0:
    /// with nothing asking for a turn the two steering pools are driven
    /// equally, and whatever asymmetry comes out is the connectome's own.
    var wingSteer: Double = 0
    /// The four wing pools' rates, as the cord last measured them — the input
    /// `WingAero` turns into each wing's stroke amplitude.
    private(set) var wingRates: [String: Double] = [:]
    /// The rate the sensor reports after its lag, degrees per second, body
    /// frame — for the readout, and for a reflex that wants to ask.
    var sensedRateDPS: SIMD3<Double> { gyro.sensedDPS }
    private(set) var hasHaltereGroups = false
    /// Are the four wing pools in this connectome? Without them the wings make
    /// no force at all, and the animal cannot leave the floor — which is worth
    /// saying out loud rather than showing as a fly that will not fly.
    private(set) var hasWingGroups = false
    /// The firing rate of the descending population, Hz, as the connectome
    /// reported it on the last update. The cord does not use it — it is here
    /// because "the pools are silent" is a claim about the *input*, and the
    /// device is the only place it can be measured (uploads/IMG_2713.png).
    private(set) var descendingRateHz: Double = 0
    /// Mean firing rate of the organ populations the cord drives, Hz.
    private(set) var organRateHz: Double = 0
    /// The firing rate of every pool this update, in `pools` order — what
    /// `activation` is filtered from, and what a per-pool readout needs.
    private(set) var poolRateHz: [Double] = []
    /// How many connectome milliseconds the rates above were measured over,
    /// from the engine. A rate averaged over one millisecond is a different
    /// animal from one averaged over a hundred, and the HUD says which.
    var harvestedMs: (() -> Double)?

    private var calibratingMs: Double = 0
    private var calibrationSamples: [Double] = []
    /// Every leg's load through the calibration window, for the campaniform
    /// organ's per-leg scale (the median of these is what "standing" means).
    private var calibrationLoads: [String: [Double]] = [:]
    /// The tarsal hairs' own state, per leg: the adapted response (0 while the
    /// leg is in the air, 1 while it stands, `touchPeak` at the instant it
    /// lands) and whether the foot was in contact on the previous update, which
    /// is what makes an *onset* an onset. Not a controller — nothing here
    /// decides what the leg does; it is the receptor's transfer function, and
    /// what it feeds is the organ's current.
    private var touchResponse: [String: Double] = [:]
    private var touchContact: [String: Bool] = [:]
    /// The load each leg carries while standing — the campaniform organ's own
    /// normalisation, measured on the body, not chosen.
    private(set) var referenceLoad: [String: Double] = [:]

    /// Hinge count, from the asset: the offset array the body expects.
    let hingeCount: Int

    // MARK: Build

    init(asset: FlyBodyAsset, source: FlyCordRateSource,
         settings: FlyCordSettings = FlyCordSettings()) {
        self.settings = settings
        self.source = source

        let hinges = asset.joints.filter { $0.kind == "hinge" }
        self.hingeCount = hinges.count
        var hingeOf: [String: Int] = [:]
        for (i, j) in hinges.enumerated() { hingeOf[j.name] = i }

        // The pools, exactly as tools/build_body.py placed them with step 3's own
        // mapper: a pool the body could not place is not in the asset's pool
        // table at all, and is listed there under `pools_not_placed`.
        for (legKey, leg) in asset.legs {
            for (name, p) in leg.pools {
                // The asset names a pool's joint by the short key step 3's mapper
                // uses ("tibia") and the hinge by its full name
                // ("tibia_T1_left"): the pool table is read *through* the leg's
                // joint table, which is also what tools/verify_loop.py checks, so
                // a pool that cannot be resolved is one this build did not place.
                guard let full = leg.joints[p.joint]?.name,
                      let hinge = hingeOf[full] else { continue }
                pools.append(Pool(name: name, group: p.group, hinge: hinge,
                                  sign: p.qposSign >= 0 ? 1 : -1,
                                  neurons: 0))
            }
            for (kind, o) in leg.organs {
                guard let group = o.group else { continue }
                // The chordotonal organ spans the knee; it is the joint step 3
                // read the reflex out at, and the joint its drive is scaled by.
                guard let joint = o.joint ?? leg.joints["tibia"]?.name,
                      let hinge = hingeOf[joint],
                      let j = leg.joints["tibia"] else { continue }
                let span = j.range.count > 1 ? abs(j.range[1] - j.range[0]) : 0
                organs.append(Organ(kind: kind, group: group, leg: legKey,
                                    hinge: hinge, rest: j.rest,
                                    halfSpan: max(1e-6, span / 2)))
            }
        }
        pools.sort { $0.group < $1.group }
        organs.sort { $0.group < $1.group }

        drivenHinges = Array(Set(pools.map { $0.hinge })).sorted()
        activation = [Double](repeating: 0, count: pools.count)
        balance = [Double](repeating: 0, count: drivenHinges.count)
        reference = [Double](repeating: 0, count: drivenHinges.count)
        calibrationSamples = [Double](repeating: 0, count: drivenHinges.count)
        offset = [Double](repeating: 0, count: hingeCount)

        // Which of the names this loop depends on the connectome actually has —
        // including the one that carries the brain's tone, because a cord whose
        // descending input is missing is standing on its sense organs alone and
        // would otherwise never say so.
        for name in Set(pools.map { $0.group } + organs.map { $0.group }
                        + [settings.descendingGroup, settings.odorGroup,
                                           settings.haltereLeftGroup,
                                           settings.haltereRightGroup]
                        + settings.wingGroups).sorted() {
            if !source.hasGroup(name) { missingGroups.append(name) }
        }
        // The antenna is the one input that comes from the world rather than
        // from the connectome, so a build without it must be able to say so:
        // otherwise its ORN group reads 0 Hz, which is what "no smell" reads
        // as, and the fly would look like it is standing in clean air while it
        // is standing in the plume.
        hasOdorGroup = !missingGroups.contains(settings.odorGroup)
        hasHaltereGroups = !missingGroups.contains(settings.haltereLeftGroup)
            && !missingGroups.contains(settings.haltereRightGroup)
        hasWingGroups = !settings.wingGroups.contains { missingGroups.contains($0) }
    }

    /// Does the shipped connectome carry the descending population? The cord
    /// does not carry the brain's tone into itself if it does not.
    var descendingPresent: Bool { !missingGroups.contains(settings.descendingGroup) }

    /// How many pools the connectome answered for, for the HUD.
    var poolsPresent: Int {
        pools.filter { !missingGroups.contains($0.group) }.count
    }

    var isCalibrated: Bool { phase == .running }

    // MARK: Update — one millisecond of cord

    /// One millisecond: what the organs say, what the pools are doing, and the
    /// excitation that follows. Returns the offset per hinge, added by the body
    /// to its resting tone and clipped there.
    ///
    /// `dtMs` is the cord's own step. The body runs at 100 µs and asks this once
    /// per millisecond of simulated time, which is the connectome's own timestep.
    @discardableResult
    func update(dtMs: Double, proprio: FlyProprioception) -> [Double] {
        // --- the brain -> cord -----------------------------------------------
        // The tone the cord runs on is the *brain's*, and it is put where the
        // reference puts it: on the descending neurons, which are the only
        // population in this connectome that carries the brain's state into the
        // cord (tools/step3_closedloop.py injects `args.desc` into `net.desc_idx`
        // on every millisecond of every mode). What the cord adds below is what
        // the *body* is reporting, which is a different thing from the brain's
        // tone: the sense organs are told what their receptors see, and at rest
        // that value happens to be the same number (assumption #10 — the
        // proprioceptive tone re-uses the brain's so that this step introduces no
        // magnitude of its own).
        descendingDrive = settings.tone
        source.setGroupDrive(settings.descendingGroup, descendingDrive)

        // --- the world -> the antenna ----------------------------------------
        // The smell is the one drive the cord does not compute. `WorldModel`
        // samples the field at the head every frame and leaves the current
        // here; this is where it reaches the connectome, through the same
        // `setGroupDrive` path the tone and the organs use, so a missing group
        // is caught by the same check rather than failing quietly.
        source.setGroupDrive(settings.odorGroup, odorDrive)

        // --- the body's rotation -> the halteres -----------------------------
        // Two drives, not one: the pair's difference carries yaw and roll and
        // its sum carries pitch, and that is only true if each population is
        // driven by its own haltere. The rate is the body's own; the afferent
        // lag (one first-order pole, assumption #31) is applied here because it
        // is a property of the receptors, not of the body.
        if hasHaltereGroups {
            let d = gyro.drive(rate: proprio.angularRate, dtMs: dtMs)
            haltereLeftDrive = d.x
            haltereRightDrive = d.y
            source.setGroupDrive(settings.haltereLeftGroup, d.x)
            source.setGroupDrive(settings.haltereRightGroup, d.y)
        }

        // --- the flight tone -> the wing motor pools --------------------------
        // The four pools are driven the way the animal drives them: the power
        // pools get the brain's flight tone, and the steering pools get the same
        // tone plus whatever steering command is on the cord. Their *rates* are
        // then read back, because the rate is the command: `WingAero` maps each
        // pool's rate against its own resting and full-drive rates to that
        // wing's stroke amplitude. Nothing here decides how much force the wings
        // make; it decides how hard the muscles are driven, and the force
        // follows from the wings and the air.
        if hasWingGroups {
            let d = wings.poolDrives(tone: settings.tone, steer: wingSteer)
            for (name, value) in d {
                source.setGroupDrive(name, value)
            }
            var rates: [String: Double] = [:]
            for name in settings.wingGroups { rates[name] = source.poolRate(name) }
            wingRates = rates
        }

        // --- the load a leg carries standing: the campaniform organ's scale ---
        // Collected across the calibration window and taken as a median. One
        // sample of a penalty contact is a number with a millisecond of the
        // solver's noise in it, and a per-leg scale built from one sample is a
        // scale that can be wrong by a factor of two on the leg that happened to
        // be between contacts — which then drives that leg's campaniform organ
        // twice as hard as its neighbours' for as long as the animal stands.
        if phase == .calibrating {
            for (leg, force) in proprio.legLoad {
                calibrationLoads[leg, default: []].append(force)
            }
        } else if referenceLoad.isEmpty {
            for (leg, samples) in calibrationLoads where !samples.isEmpty {
                referenceLoad[leg] = median(samples)
            }
            // The touch organ's state belongs to the receptor, and this animal
            // has been standing for the whole window: a fly that has been on its
            // feet for 300 ms does not *land* when the loop starts. Seed each
            // leg's contact state from the calibration's own samples, so the
            // first running millisecond is the stance and the channel's first
            // event is the first real change of contact.
            if touchContact.isEmpty {
                for (leg, samples) in calibrationLoads where !samples.isEmpty {
                    let ref = referenceLoad[leg] ?? 0
                    let down = ref > 1e-9
                        && median(samples) > settings.touchContactFraction * ref
                    touchContact[leg] = down
                    touchResponse[leg] = down ? 1 : 0
                }
            }
        }

        // --- body -> organ ---------------------------------------------------
        if phase == .running {
            for organ in organs where settings.channels.contains(organ.kind) {
                let value: Double
                switch organ.kind {
                case "chordotonal":
                    // x: how far the knee is from standing, over half its range.
                    // Published polarity: flexion stretches the organ, and a
                    // stretched chordotonal organ is silenced. Assumption #11.
                    let x = organ.halfSpan > 0
                        ? min(1, max(-1, (angle(proprio, organ.hinge) - organ.rest)
                                          / organ.halfSpan))
                        : 0
                    value = settings.tone
                          * (1 - settings.polarity * settings.kappa * x)
                case "campaniform":
                    // A strain gauge: this leg's share of the floor force, in
                    // units of the force it carries standing. There is no free
                    // gain in it. Assumption #12.
                    let load = proprio.legLoad[organ.leg] ?? 0
                    let ref = referenceLoad[organ.leg] ?? 0
                    value = ref > 1e-9 ? settings.tone * (load / ref) : settings.tone
                case "tactile":
                    // A hair, not a gauge. It reports that the tarsus is *in
                    // contact* — the event, not the force — and it adapts while
                    // the foot stays there, so what it sends is an onset, a
                    // falling plateau, and a silence when the leg lifts. This is
                    // the gap docs/AUDIT.md row 12 names: the campaniform organ
                    // carries the load, and a load is the same number whether the
                    // foot has just landed or has been standing for a second.
                    //
                    // The floor is the only surface this body can be in contact
                    // with, and the force under a foot is the same number the
                    // campaniform organ reads; the difference is the threshold,
                    // the onset and the adaptation, all three of which are
                    // assumptions #41 and #42.
                    let load = proprio.legLoad[organ.leg] ?? 0
                    let ref = referenceLoad[organ.leg] ?? 0
                    let on = ref > 1e-9 ? settings.touchContactFraction * ref : 0
                    let off = on * settings.touchHysteresis
                    let wasDown = touchContact[organ.leg] ?? false
                    var h = touchResponse[organ.leg] ?? 0
                    let down = wasDown ? load > off : load > on
                    let a = min(1, dtMs / max(1e-6, settings.touchAdaptMs))
                    if down {
                        // Rising edge: the deflection is largest before the
                        // receptor adapts. While the foot stays down the
                        // response decays towards 1 — the adapted rate a
                        // standing leg's hairs hold, which is the value the
                        // organ is clamped at while the stance is measured.
                        h = wasDown ? h + (1 - h) * a : settings.touchPeak
                    } else {
                        h += (0 - h) * a
                    }
                    touchContact[organ.leg] = down
                    touchResponse[organ.leg] = h
                    value = settings.tone * h
                default:
                    value = settings.tone
                }
                let driven = max(0, value)
                organDrive[organ.group] = driven
                source.setGroupDrive(organ.group, driven)
            }
        } else {
            // Calibrating: the organs are held at the value they have while
            // standing, so the balance that comes back is the stance's and
            // nothing else. Step 3 calls this "clamped".
            for organ in organs {
                organDrive[organ.group] = settings.tone
                source.setGroupDrive(organ.group, settings.tone)
            }
        }

        // --- cord -> muscle --------------------------------------------------
        // A pool's rate, filtered as a muscle fuses it.
        let alpha = settings.tauMuscleMs > 0
            ? min(1, dtMs / settings.tauMuscleMs) : 1
        if poolRateHz.count != pools.count {
            poolRateHz = [Double](repeating: 0, count: pools.count)
        }
        for (i, pool) in pools.enumerated() {
            let rate = source.poolRate(pool.group)
            poolRateHz[i] = rate
            activation[i] += (rate - activation[i]) * alpha
        }
        // The loop's own inputs, measured rather than assumed: the population
        // the brain's tone is injected into, and the organs the body drives.
        descendingRateHz = source.poolRate(settings.descendingGroup)
        var organSum = 0.0, organN = 0
        for organ in organs where settings.channels.contains(organ.kind) {
            organSum += source.poolRate(organ.group)
            organN += 1
        }
        organRateHz = organN > 0 ? organSum / Double(organN) : 0

        // The balance of each driven hinge: the ratio of the two antagonists'
        // activity, so how *large* the rates are drops out of the command
        // (assumption #8 — the synaptic scale N* is not in this loop).
        for (k, hinge) in drivenHinges.enumerated() {
            var up = 0.0, down = 0.0
            for (i, pool) in pools.enumerated() where pool.hinge == hinge {
                if pool.sign > 0 { up += activation[i] } else { down += activation[i] }
            }
            let total = up + down
            balance[k] = total > 1e-9 ? up / total : 0
        }

        // --- the reference, measured once ------------------------------------
        if phase == .calibrating {
            for k in 0..<drivenHinges.count { calibrationSamples[k] += balance[k] }
            calibratingMs += dtMs
            if calibratingMs >= settings.calibrateMs {
                for k in 0..<drivenHinges.count {
                    reference[k] = calibrationSamples[k] / max(1, calibratingMs / dtMs)
                }
                phase = .running
            }
        }

        // --- muscle excitation ------------------------------------------------
        for o in 0..<offset.count { offset[o] = 0 }
        // While calibrating there is nothing to command *towards*: `reference`
        // is still zero, so `gain * (balance − 0)` would be a push of up to
        // `gain` held for the whole 300 ms window — applied to an animal that is
        // supposed to be standing still so that its stance can be measured at
        // all. Step 3's `mode="clamped"`, which is where this phase comes from,
        // commands every joint to the rest pose while `b_ref` is measured; the
        // equivalent here is to command nothing and let muscle tone hold the
        // animal, which is what returning early with a zero offset does.
        guard phase == .running else { return offset }
        for (k, hinge) in drivenHinges.enumerated() where hinge < offset.count {
            let command = settings.gain * (balance[k] - reference[k])
            offset[hinge] = min(1, max(-1, command))
        }
        return offset
    }

    private func angle(_ p: FlyProprioception, _ hinge: Int) -> Double {
        hinge < p.angle.count ? p.angle[hinge] : 0
    }

    /// The middle of a sample, by value — the load a leg carries when it is not
    /// between contacts. `sorted()` on a few hundred doubles, once per leg.
    private func median(_ values: [Double]) -> Double {
        let s = values.sorted()
        guard !s.isEmpty else { return 0 }
        return s.count % 2 == 1 ? s[s.count / 2]
                                : 0.5 * (s[s.count / 2 - 1] + s[s.count / 2])
    }

    // MARK: Readouts

    /// Mean activation of the pools, Hz — "how hard the cord is pushing".
    var meanPoolHz: Double {
        guard !activation.isEmpty else { return 0 }
        return activation.reduce(0, +) / Double(activation.count)
    }

    /// The pools that are firing at all.
    var activePools: Int { activation.filter { $0 >= 1 }.count }

    /// How many feet the touch organ says are in contact — the channel's own
    /// readout, so "the animal is standing", "the leg is in the air" and
    /// "the touch channel is off" cannot be confused on the screen.
    var touchFeetDown: Int { touchContact.values.filter { $0 }.count }

    /// The loudest pools, by the rate the connectome reported, for a per-pool
    /// readout — `[("T1_left tibia_flexor", 12.4), ...]`.
    func loudestPools(_ n: Int = 3) -> [(String, Double)] {
        pools.indices
            .sorted { poolRateHz.indices.contains($0) && poolRateHz.indices.contains($1)
                        ? poolRateHz[$0] > poolRateHz[$1] : false }
            .prefix(n)
            .map { i in
                let parts = pools[i].group.split(separator: ":")
                let leg = parts.count > 1 ? String(parts[1]) : "?"
                return ("\(leg) \(pools[i].name)", poolRateHz.indices.contains(i) ? poolRateHz[i] : 0)
            }
    }

    /// Highest active muscle/pool excitation for HUD observability (item 22).
    var peakExcitationSummary: String {
        guard phase == .running, !pools.isEmpty, !activation.isEmpty else { return "" }
        let n = min(pools.count, activation.count)
        guard let bestIdx = (0..<n).max(by: { activation[$0] < activation[$1] }) else { return "" }
        let p = pools[bestIdx]
        let pct = Int((activation[bestIdx] * 100.0).rounded())
        let hz = poolRateHz.indices.contains(bestIdx) ? poolRateHz[bestIdx] : 0
        let parts = p.group.split(separator: ":")
        let leg = parts.count > 1 ? String(parts[1]) : "?"
        return String(format: " · peak %@ %@ %d%% (%.0f Hz)", leg, p.name, pct, hz)
    }

    /// One line for the HUD: the state of the loop, in the animal's terms.
    var summary: String {
        switch phase {
        case .calibrating:
            return String(format: "measuring the stance · %d pools", pools.count)
        case .running:
            // The output (pools), then the inputs that produced it: the
            // population the tone is injected into, the organs the body
            // drives, and the tone itself. A cord that reads 0/42 while the
            // neurons it is talking to are at 0 Hz is a broken *input*; one
            // that reads 0/42 with descending at 15 Hz is a broken balance.
            // Without both halves on the screen neither can be told apart
            // (this is item 22's per-pool readout, and item 27's measurement).
            // The touch channel reports its own input the way the load channel
            // does: `touch 5/6` is five feet in contact, and it is only printed
            // when the channel is on, because 0/6 with the channel off would
            // read as an animal in the air.
            let touch = settings.channels.contains("tactile")
                ? String(format: " · touch %d/6", touchFeetDown) : ""
            return String(format: "%d/%d pools · %.1f Hz · desc %.1f Hz (tone %.1f) · organs %.1f Hz%@%@ · %@",
                          activePools, pools.count, meanPoolHz,
                          descendingRateHz, descendingDrive, organRateHz,
                          touch,
                          peakExcitationSummary,
                          settings.channels.sorted().joined(separator: "+"))
        }
    }
}

// MARK: - The cord over the running connectome

/// `FlyCordRateSource` over `SimulationEngine`: the names go straight through,
/// because `tools/motor_pools.py` names them in both the asset and the binary.
final class SimulationRateSource: FlyCordRateSource {
    private let engine: SimulationEngine
    private let groups: Set<String>

    init(engine: SimulationEngine, groups: [String]) {
        self.engine = engine
        self.groups = Set(groups)
    }

    func hasGroup(_ name: String) -> Bool { groups.contains(name) }
    func poolRate(_ name: String) -> Double { Double(engine.groupRate(name)) }
    func setGroupDrive(_ name: String, _ value: Double) {
        engine.setGroupDrive(name, Float(value))
    }
}
