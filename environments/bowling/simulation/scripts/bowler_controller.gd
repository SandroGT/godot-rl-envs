extends RefCounted

## Physical bowler controls, state encoding and presentation. World physics lives in bowling_world.gd.
const HELD_BALL_OFFSET := Vector3(0.205, 0.0, 0.0)

var world
var maximum_start_z = 13.5


func _init(bowling_world) -> void:
	world = bowling_world


func _rl_apply_body_action(actions: Array[float]) -> void:
	if world.settled:
		return
	if world.released:
		return
	if actions.size() != world.articulated_bowler.get_action_size():
		push_error("Expected %d actions, received %d." % [world.articulated_bowler.get_action_size(), actions.size()])
		return
	world.decision_step += 1
	world.last_action_name = "release" if actions[-1] > 0.0 else "body_targets"
	world.last_action_decision_step = world.decision_step
	world.articulated_bowler.set_motor_actions(actions)
	if world.released:
		return
	world.approach_step += 1
	if world.approach_step >= world.MAX_APPROACH_STEPS:
		world.foul = true
		world.foul_reason = "release_timeout"
		world.settled = true
		world._emit_event({
			"type": "episode_ended",
			"reason": "release_timeout",
			"body": world.articulated_bowler.get_body_state(),
			"ball": world._ball_state(),
			"pins": world._pin_states(),
		})
	else:
		world.pending_control_event = {
			"action": actions.duplicate(),
			"action_kind": "body_targets",
		}


func _hold_ball_in_hand() -> void:
	var hand = world.articulated_bowler.get_body("HandR")
	if world.ball.get_parent() != hand:
		world.ball.reparent(hand, false)
	world.ball.position = HELD_BALL_OFFSET
	world.ball.rotation = Vector3.ZERO
	world.ball.freeze = true
	world.ball.collision_layer = 0
	world.ball.collision_mask = 0


func _on_character_release_requested() -> void:
	if world.released or world.settled:
		return
	var hand = world.articulated_bowler.get_body("HandR")
	var release_position = world.ball.global_position
	var inherited_linear_velocity = hand.linear_velocity + hand.angular_velocity.cross(
		release_position - hand.global_position
	)
	# The ball leaves the hand already rolling forward, instead of copying the hand's spin
	# (a pendulum swing gives backspin that friction turns into lost speed).
	var radius: float = world.ball.get_node("CollisionShape3D").shape.radius
	var horizontal_velocity := Vector3(inherited_linear_velocity.x, 0.0, inherited_linear_velocity.z)
	var inherited_angular_velocity := Vector3.UP.cross(horizontal_velocity) / radius
	world.ball.reparent(world.ball_home_parent, true)
	world.ball.collision_layer = 1
	world.ball.collision_mask = 1
	# Unfreeze before setting velocity: Jolt discards velocity set on a frozen body.
	world.ball.freeze = false
	world.ball.linear_velocity = inherited_linear_velocity
	world.ball.angular_velocity = inherited_angular_velocity
	world.release_values = {
		"hand": "HandR",
		"position": [release_position.x, release_position.y, release_position.z],
		"linear_velocity": [inherited_linear_velocity.x, inherited_linear_velocity.y, inherited_linear_velocity.z],
		"angular_velocity": [inherited_angular_velocity.x, inherited_angular_velocity.y, inherited_angular_velocity.z],
	}
	world._begin_roll()


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("reset_throw"):
		world._reset_throw(world.rng.randi())
	elif event.is_action_pressed("release_ball"):
		_on_character_release_requested()


func reset_pose() -> void:
	world.bowler_marker.position = Vector3(world.bowler_x, 0.04, world.start_z + 0.45)
	world.bowler_marker.rotation = Vector3.ZERO
	_hold_ball_in_hand()
	world.articulated_bowler.set_simulation_active(true)


func _rl_apply_action(action: Variant) -> void:
	if typeof(action) != TYPE_ARRAY:
		push_error("Expected an array of continuous actions.")
		return
	var body_actions: Array[float] = []
	for value in action:
		body_actions.append(float(value))
	_rl_apply_body_action(body_actions)


func _rl_validate_action(action: Variant) -> Dictionary:
	if typeof(action) != TYPE_ARRAY:
		return {"code": "invalid_action", "message": "Expected a 27-value array."}
	if action.size() != world.articulated_bowler.get_action_size():
		return {
			"code": "invalid_action",
			"message": "Expected %d values, received %d." % [world.articulated_bowler.get_action_size(), action.size()],
		}
	for value in action:
		if typeof(value) != TYPE_INT and typeof(value) != TYPE_FLOAT:
			return {"code": "invalid_action", "message": "Every action value must be numeric."}
		if not is_finite(float(value)) or absf(float(value)) > 1.0:
			return {"code": "invalid_action", "message": "Action values must be finite and in [-1, 1]."}
	return {}


func _observation() -> Array[float]:
	var observation: Array[float] = world.articulated_bowler.get_observation().duplicate()
	observation.append_array([
		world.ball.global_position.x, world.ball.global_position.y, world.ball.global_position.z,
		world.ball.linear_velocity.x, world.ball.linear_velocity.y, world.ball.linear_velocity.z,
		world.ball.angular_velocity.x, world.ball.angular_velocity.y, world.ball.angular_velocity.z,
	])
	for pin in world.pins:
		observation.append(1.0 if pin.is_standing() else 0.0)
	observation.append_array(world._absolute_geometry())
	return observation


func extra_info() -> Dictionary:
	return {"action_names": world.articulated_bowler.get_action_names(),
		"action_size": world.articulated_bowler.get_action_size(),
		"body": world.articulated_bowler.get_body_state()}


func description() -> Dictionary:
	return {
		"observation_size": 206,
		"geometry_offset": 172,
		"action_space": {
			"kind": "box",
			"shape": [world.articulated_bowler.get_action_size()],
			"n": 0,
			"low": -1.0,
			"high": 1.0,
			"names": Array(world.articulated_bowler.get_action_names()),
		},
	}


func update_hud(state_text: String) -> void:
	world.hud.text = "Bowling\n%s\nDecision %d   Last action: %s\nBall: %s   Pins down: %d %s" % [
		state_text, world.decision_step, world.last_action_name,
		"released" if world.released else "held", world.pins_down, str(world.pins_down_ids),
	]


func extra_telemetry() -> Dictionary:
	return {"release": world.release_values.duplicate()}

