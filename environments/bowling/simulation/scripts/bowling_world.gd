extends Node3D

## Runtime behavior for the editor-authored bowling scene.
## Geometry, materials, collision shapes, lights, and cameras live in .tscn files.

signal environment_event(event: Dictionary)

## Fixed scene cameras, plus "bowler" and "follow", which exist only when rendering a replay.
const CAMERA_NAMES := ["overview", "side", "pins", "bowler", "follow"]
const LANE_HALF_WIDTH := 0.525
const FOUL_LINE_Z := 10.0
const START_Z := 10.8
const MAX_BOWLER_X := 0.25
const MAX_APPROACH_STEPS := 60
const SETTLE_TIMEOUT := 8.0
## Body pose is reported this long after release (or at roll end if sooner), so a task can
## judge whether the bowler stayed on its feet after the throw.
const POST_RELEASE_CHECK_TIME := 1.0
const SETTLE_HOLD_TIME := 0.75
const TRAJECTORY_SAMPLE_INTERVAL := 0.05
const CONTROL_PHYSICS_TICKS := 2
const PIT_PARK_HEIGHT := -0.15
# A ball resting in the gutter has its centre 3.8 cm above the lane (10.8 cm on the lane).
const GUTTER_BALL_HEIGHT := 0.06
# The ball cannot touch a pin while its centre is short of this line (head pin at z=-9).
const PIN_DECK_NEAR_Z := -8.3

@onready var ball: RigidBody3D = $Ball
@onready var pin_rack: Node3D = $Pins
@onready var bowler_marker: Node3D = $BowlerMarker
@onready var articulated_bowler: ArticulatedBowler = $BowlerMarker/ArticulatedBowler
@onready var cameras_root: Node3D = $Cameras
@onready var hud: Label = $HUD/Status

var rng := RandomNumberGenerator.new()
var pins: Array[BowlingPin] = []
var pin_start_transforms: Array[Transform3D] = []

var bowler_x := 0.0
var start_z := START_Z
var foul_reason := ""
var approach_step := 0
var released := false
var settled := false
var foul := false
var truncated := false
var roll_time := 0.0
var still_time := 0.0
var post_release_checked := false
var pins_down := 0
var release_values: Dictionary = {}
var pins_down_ids: Array[int] = []
var pin_down_events: Array[Dictionary] = []
var ball_trajectory: Array[Array] = []
var trajectory_sample_elapsed := 0.0
var decision_step := 0
var last_action_name := "none"
var last_action_decision_step := 0
var next_event_index := 0
var pending_events: Array[Dictionary] = []
var pending_control_event: Dictionary = {}
var controller
var ball_home_parent: Node
## True while the bridge records this throw. A recorded throw is always rolled to its end.
var recording := false
var replay_cameras: Node3D


func _ready() -> void:
	controller = preload("res://scripts/bowler_controller.gd").new(self)
	ball_home_parent = ball.get_parent()
	for camera_name in ["overview", "side", "pins"]:
		if cameras_root.get_node_or_null(NodePath(_camera_node_name(camera_name))) == null:
			push_error("Bowling scene is missing the '%s' camera." % camera_name)
	for child in pin_rack.get_children():
		if child is BowlingPin:
			pins.append(child)
			pin_start_transforms.append(child.transform)
			child.went_down.connect(_on_pin_went_down)
	if pins.size() != 10:
		push_error("Bowling scene must contain exactly 10 BowlingPin nodes; found %d." % pins.size())
	articulated_bowler.release_requested.connect(_on_character_release_requested)
	_reset_throw(0)


func _unhandled_input(event: InputEvent) -> void:
	controller._unhandled_input(event)


func _physics_process(delta: float) -> void:
	if not settled:
		_check_foul_line()
	if released and not settled:
		roll_time += delta
		trajectory_sample_elapsed += delta
		if trajectory_sample_elapsed >= TRAJECTORY_SAMPLE_INTERVAL:
			trajectory_sample_elapsed -= TRAJECTORY_SAMPLE_INTERVAL
			_record_ball_sample()
		# Park the ball once it has dropped into the pit, so it cannot roll around the pit floor.
		if ball.position.z < -10.0 and ball.position.y < PIT_PARK_HEIGHT and not ball.freeze:
			ball.linear_velocity = Vector3.ZERO
			ball.angular_velocity = Vector3.ZERO
			ball.freeze = true
		if not post_release_checked and roll_time >= POST_RELEASE_CHECK_TIME:
			_emit_post_release_body()
		_update_settle_state(delta)
	_update_hud()


func _reset_throw(seed: int) -> void:
	rng.seed = seed
	bowler_x = rng.randf_range(-MAX_BOWLER_X, MAX_BOWLER_X)
	start_z = rng.randf_range(START_Z, controller.maximum_start_z)
	approach_step = 0
	released = false
	settled = false
	foul = false
	foul_reason = ""
	truncated = false
	roll_time = 0.0
	still_time = 0.0
	post_release_checked = false
	pins_down = 0
	release_values = {}
	pins_down_ids.clear()
	pin_down_events.clear()
	ball_trajectory.clear()
	trajectory_sample_elapsed = 0.0
	decision_step = 0
	last_action_name = "reset"
	last_action_decision_step = 0
	next_event_index = 0
	pending_events.clear()
	pending_control_event.clear()

	if ball.get_parent() != ball_home_parent:
		ball.reparent(ball_home_parent, true)
	ball.freeze = true
	ball.collision_layer = 1
	ball.collision_mask = 1
	ball.rotation = Vector3.ZERO
	ball.linear_velocity = Vector3.ZERO
	ball.angular_velocity = Vector3.ZERO
	articulated_bowler.reset_pose()
	controller.reset_pose()
	for pin_index in pins.size():
		var pin := pins[pin_index]
		pin.reset_pin(pin_start_transforms[pin_index])
	_emit_event({
		"type": "episode_started",
		"body": articulated_bowler.get_body_state(),
		"ball": _ball_state(),
		"pins": _pin_states(),
	})


func _rl_reset(seed: int, options: Dictionary = {}) -> Dictionary:
	var requested = options.get("recording", false)
	recording = bool(requested.get("enabled", true)) if typeof(requested) == TYPE_DICTIONARY else requested == true
	_reset_throw(seed)
	return {"obs": _observation(), "info": _info(true)}


func _rl_apply_action(action: Variant) -> void:
	controller._rl_apply_action(action)


func _rl_validate_action(action: Variant) -> Dictionary:
	if settled:
		return {"code": "episode_finished", "message": "Call reset() before step()."}
	return controller._rl_validate_action(action)


func _on_character_release_requested() -> void:
	controller._on_character_release_requested()


func _begin_roll() -> void:
	for pin in pins:
		pin.arm_detection()
		pin.freeze = false
	ball.freeze = false
	released = true
	_record_ball_sample()
	_emit_event({
		"type": "ball_released",
		"body": articulated_bowler.get_body_state(),
		"ball": _ball_state(),
		"release": release_values.duplicate(),
	})


func _update_settle_state(delta: float) -> void:
	if _is_decided_gutter_ball():
		_finish_roll(false, "gutter")
		return
	# Spin limit = rolling at the speed limit (0.18 / 0.108 m radius) plus margin, so a ball rocking
	# in the gutter (Jolt has no rolling resistance) can settle; a ball spinning in place cannot.
	var bodies_still := ball.linear_velocity.length() < 0.18 and ball.angular_velocity.length() < 2.0
	for pin in pins:
		# A downed pin can rock on its curved side for seconds (Jolt has no rolling resistance),
		# too slowly to topple another pin; only a standing pin must be fully at rest.
		if pin.is_standing():
			bodies_still = bodies_still and pin.linear_velocity.length() < 0.10 and pin.angular_velocity.length() < 0.25
		else:
			bodies_still = bodies_still and pin.linear_velocity.length() < 0.25
	still_time = still_time + delta if bodies_still and roll_time > 1.0 else 0.0
	if still_time >= SETTLE_HOLD_TIME:
		_finish_roll(false)
	elif roll_time >= SETTLE_TIMEOUT:
		_finish_roll(true)


## The dividers keep a gutter ball in the gutter, and the gutter runs beside the rack, so once the
## ball has dropped in before the deck with every pin standing, the throw scores zero. Ending
## here skips simulating the rest of a pointless roll. Recordings keep the full roll.
func _is_decided_gutter_ball() -> bool:
	return (
		not recording
		and pins_down_ids.is_empty()
		and absf(ball.position.x) > LANE_HALF_WIDTH
		and ball.position.y < GUTTER_BALL_HEIGHT
		and absf(ball.linear_velocity.y) < 0.3
		and ball.position.z > PIN_DECK_NEAR_Z
	)


func _emit_post_release_body() -> void:
	post_release_checked = true
	_emit_event({"type": "post_release_body", "body": articulated_bowler.get_body_state()})


func _finish_roll(hit_timeout: bool, reason := "settled") -> void:
	if not post_release_checked:
		_emit_post_release_body()
	settled = true
	truncated = hit_timeout
	for pin in pins:
		pin.evaluate_down_state()
	pins_down_ids.sort()
	pins_down = pins_down_ids.size()
	_record_ball_sample()
	_emit_event({
		"type": "roll_ended",
		"reason": "physics_timeout" if hit_timeout else reason,
		"body": articulated_bowler.get_body_state(),
		"ball": _ball_state(),
		"pins": _pin_states(),
		"downed_pins": pins_down_ids.duplicate(),
		"pin_down_events": pin_down_events.duplicate(true),
		"ball_trajectory": ball_trajectory.duplicate(true),
	})


func _on_pin_went_down(pin_number: int) -> void:
	if not released or foul or pins_down_ids.has(pin_number):
		return
	pins_down_ids.append(pin_number)
	pins_down = pins_down_ids.size()
	pin_down_events.append({
		"pin": pin_number,
		"time": roll_time,
		"ball_position": [ball.position.x, ball.position.y, ball.position.z],
		"ball_velocity": [ball.linear_velocity.x, ball.linear_velocity.y, ball.linear_velocity.z],
	})


func _record_ball_sample() -> void:
	ball_trajectory.append([
		ball.position.z,
		ball.position.x,
		ball.linear_velocity.z,
		ball.linear_velocity.x,
	])


func _observation() -> Array[float]:
	return controller._observation()


func _character_position() -> Vector3:
	return articulated_bowler.get_body("Pelvis").global_position


func _absolute_geometry() -> Array[float]:
	var character := _character_position()
	var values: Array[float] = [character.x, character.y, character.z, FOUL_LINE_Z]
	for pin in pins:
		values.append_array([pin.global_position.x, pin.global_position.y, pin.global_position.z])
	return values


func _check_foul_line() -> void:
	# The lower legs stand for the feet: a lower leg crossing the line is illegal even in the
	# air; a fallen hand or torso touching the floor beyond the line is also illegal. An
	# airborne hand and the released ball may overhang it.
	for body_name in ArticulatedBowler.BODY_ORDER:
		var body := articulated_bowler.get_body(body_name)
		var collider := body.get_node("CollisionShape3D") as CollisionShape3D
		var bounds: AABB = collider.global_transform * collider.shape.get_debug_mesh().get_aabb()
		var is_foot: bool = body_name == "LowerLegL" or body_name == "LowerLegR"
		if bounds.position.z <= FOUL_LINE_Z and (is_foot or bounds.position.y <= 0.08):
			_end_foul("foul_line", str(body_name))
			return


func _end_foul(reason: String, body_name: String) -> void:
	if settled:
		return
	foul = true
	foul_reason = reason
	settled = true
	truncated = false
	ball.freeze = true
	articulated_bowler.set_simulation_active(false)
	for pin in pins:
		pin.freeze = true
	_emit_event({"type": "episode_ended", "reason": reason, "body_part": body_name,
		"body": articulated_bowler.get_body_state(), "ball": _ball_state(), "pins": _pin_states()})


func _rl_observe() -> Dictionary:
	_flush_control_event()
	return {
		"obs": _observation(),
		"reward": 0.0,
		"terminated": settled and not truncated,
		"truncated": truncated,
		"info": _info(true),
	}


func _rl_transition_ready() -> bool:
	return not released or settled


func _rl_describe() -> Dictionary:
	var description: Dictionary = controller.description()
	description.merge({
		"env": "bowling",
		"env_version": "0.1.0",
		"control_physics_ticks": CONTROL_PHYSICS_TICKS,
		"observation_schema": "bowling_absolute_v2",
		"physics_engine": ProjectSettings.get_setting("physics/3d/physics_engine"),
		"servo_frequency": ArticulatedBowler.SERVO_FREQUENCY,
		"servo_damping_ratio": ArticulatedBowler.SERVO_DAMPING_RATIO,
		"motor_speed_limit": ArticulatedBowler.MAXIMUM_MOTOR_SPEED,
		"joint_torque": ArticulatedBowler.JOINT_TORQUE.duplicate(),
		"coordinates": {"frame": "world", "units": "metres", "up": "+Y", "down_lane": "-Z"},
		"cameras": CAMERA_NAMES.duplicate(),
	})
	return description


func _info(include_events := false) -> Dictionary:
	var info := {
		"phase": _phase(),
		"pins_down_this_throw": pins_down,
		"pins_down": pins_down_ids.duplicate(),
		"pins_standing": _pin_standing_flags(),
		"pin_down_events": pin_down_events.duplicate(true),
		"is_strike": pins_down == 10,
		"is_gutter": released and absf(ball.position.x) > LANE_HALF_WIDTH,
		"is_foul": foul,
		"foul_reason": foul_reason,
		"character_position": Array(_absolute_geometry().slice(0, 3)),
		"ball": _ball_state(),
		"pins": _pin_states(),
		"foul_line_z": FOUL_LINE_Z,
		"release": release_values.duplicate(),
		"ball_trajectory": ball_trajectory.duplicate(true),
		"observation_size": _observation().size(),
		"control_physics_ticks": CONTROL_PHYSICS_TICKS,
		"telemetry": _telemetry(),
	}
	info.merge(controller.extra_info())
	if include_events:
		info["events"] = consume_events()
	return info


func consume_events() -> Array[Dictionary]:
	var events: Array[Dictionary] = pending_events.duplicate(true)
	pending_events.clear()
	return events


func _flush_control_event() -> void:
	if pending_control_event.is_empty():
		return
	var event := pending_control_event.duplicate(true)
	pending_control_event.clear()
	event["type"] = "control_step"
	event["body"] = articulated_bowler.get_body_state()
	event["ball"] = _ball_state()
	_emit_event(event)


## Replay rendering only (called by the RL bridge): build the replay cameras for this take.
func _rl_replay_started(replay: Dictionary, camera_name: String) -> void:
	# Reset grips the ball under the right hand, but replays record it at the scene root.
	# Without this the replayed ball stays in the hand for the whole take.
	if ball.get_parent() != ball_home_parent:
		ball.reparent(ball_home_parent, true)
	$HUD.hide()
	replay_cameras = preload("res://scripts/replay_cameras.gd").new()
	add_child(replay_cameras)
	replay_cameras.setup(self, replay, camera_name)


## Replay rendering only: the text shown over a frame when the overlay is on.
func _rl_replay_overlay(telemetry: Dictionary) -> String:
	return "Bowling replay\n%s\nDecision %d   Last action: %s\nBall: %s   Pins down: %s" % [
		str(telemetry.get("phase", "control")).to_upper(),
		int(telemetry.get("decision_step", 0)),
		str(telemetry.get("last_action", "none")),
		"held" if bool(telemetry.get("ball_held", false)) else "released",
		str(telemetry.get("pins_down", [])),
	]


## Replay rendering only: the bridge has placed every body for this frame; aim the camera.
func _rl_replay_frame(frame_index: int, frame: Dictionary) -> void:
	if replay_cameras != null:
		replay_cameras.apply_frame(frame_index, frame)


func _select_preview_camera(camera_name: String) -> void:
	var selected_path := _camera_node_name(camera_name)
	for child in cameras_root.get_children():
		if child is Camera3D:
			child.current = child.name == selected_path


func _camera_node_name(camera_name: String) -> StringName:
	match camera_name:
		"side":
			return &"Side"
		"pins":
			return &"Pins"
		_:
			return &"Overview"


## Recording (called by the RL bridge): the bodies whose transforms make up a replay, each
## under the node path it has in a freshly loaded scene (the ball is at the root there, not
## in the hand).
func _rl_replay_bodies() -> Dictionary:
	var bodies := {"Ball": ball}
	for pin in pins:
		bodies["Pins/%s" % pin.name] = pin
	for body_name in ArticulatedBowler.BODY_ORDER:
		bodies["BowlerMarker/ArticulatedBowler/Bodies/%s" % body_name] = articulated_bowler.get_body(body_name)
	return bodies


## Recording (called by the RL bridge): stored with every replay frame, for the overlay and
## the replay cameras.
func _rl_telemetry() -> Dictionary:
	return _telemetry()


func _emit_event(event: Dictionary) -> void:
	event["event_index"] = next_event_index
	event["decision_step"] = decision_step
	event["roll_time"] = roll_time
	event["phase"] = _phase()
	event["telemetry"] = _telemetry()
	next_event_index += 1
	pending_events.append(event)
	environment_event.emit(event)


func _phase() -> String:
	if settled:
		return "terminal"
	if released:
		return "rolling"
	return "control"


func _ball_state() -> Dictionary:
	var rotation := ball.global_transform.basis.get_rotation_quaternion()
	return {
		"position": [ball.global_position.x, ball.global_position.y, ball.global_position.z],
		"rotation": [rotation.x, rotation.y, rotation.z, rotation.w],
		"linear_velocity": [ball.linear_velocity.x, ball.linear_velocity.y, ball.linear_velocity.z],
		"angular_velocity": [ball.angular_velocity.x, ball.angular_velocity.y, ball.angular_velocity.z],
		"held": not released,
	}


func _pin_states() -> Array[Dictionary]:
	var states: Array[Dictionary] = []
	for pin in pins:
		var rotation := pin.global_transform.basis.get_rotation_quaternion()
		states.append({
			"id": pin.pin_number,
			"standing": pin.is_standing(),
			"position": [pin.global_position.x, pin.global_position.y, pin.global_position.z],
			"rotation": [rotation.x, rotation.y, rotation.z, rotation.w],
		})
	return states


func _pin_standing_flags() -> Array[bool]:
	var flags: Array[bool] = []
	for pin in pins:
		flags.append(pin.is_standing())
	return flags


func _update_hud() -> void:
	var state_text := "CONTROL"
	if foul:
		state_text = "FOUL - press R"
	elif settled:
		state_text = "%d pins %s - press R" % [pins_down, str(pins_down_ids)]
	elif released:
		state_text = "ROLLING"
	controller.update_hud(state_text)


func _telemetry() -> Dictionary:
	var values := {
		"decision_step": decision_step,
		"last_action": last_action_name,
		"last_action_step": last_action_decision_step,
		"phase": _phase(),
		"ball_held": not released,
		"pins_down": pins_down_ids.duplicate(),
	}
	values.merge(controller.extra_telemetry())
	return values
