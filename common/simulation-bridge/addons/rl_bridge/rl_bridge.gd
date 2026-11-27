extends Node

## The Godot half of the RL bridge, registered as an autoload.
##
## Agent mode (the default): connects to Python, advances the scene one decision at a time and,
## when asked, records the episode as the transforms of the environment's bodies.
## Replay mode: plays a recorded episode back, frame by frame, for rendering.
##
## The environment is the current scene. Its hooks are described in docs/adding-an-environment.md.

const PROTOCOL_VERSION := 0
const RECORDING_FORMATS := ["replay", "gif", "mp4"]
const RECORDING_LAYOUTS := ["single", "grid", "picture_in_picture", "director", "separate"]

var peer := StreamPeerTCP.new()
var port := 0
var hello_sent := false
var reset_received := false
var episode_finished := false
var pending_frame_size := -1
var pending_step_id := -1
var pending_step_ticks := 0
var step_advanced := false
var quit_requested := false
var bridge_mode := "agent"

var recording := {"enabled": false}
var recorded_nodes: Array[Node3D] = []
var recorded_paths: Array[String] = []
var recorded_frames: Array[Dictionary] = []

var replay_initialized := false
var replay_data: Dictionary = {}
var replay_frame_index := 0
var replay_output_fps := 30
var replay_overlay: Label


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	bridge_mode = _read_argument("--rl-mode=", "agent")
	if bridge_mode == "replay":
		return
	port = int(_read_argument("--rl-port=", "0"))
	if port <= 0:
		set_process(false)
		set_physics_process(false)
		return
	peer.big_endian = false
	var error := peer.connect_to_host("127.0.0.1", port)
	if error != OK:
		push_error("RL bridge could not connect to Python on port %d: %s" % [port, error_string(error)])


func _process(_delta: float) -> void:
	if bridge_mode == "replay":
		if replay_initialized:
			_advance_replay()
		else:
			_start_replay_if_ready()
		return
	if port <= 0:
		return
	peer.poll()
	if peer.get_status() == StreamPeerTCP.STATUS_CONNECTED:
		if not hello_sent:
			peer.set_no_delay(true)
			_send_hello_if_ready()
		_receive_messages()
	if get_tree().paused and pending_step_id < 0:
		OS.delay_msec(1)
	if quit_requested:
		get_tree().quit()


func _physics_process(_delta: float) -> void:
	if pending_step_id < 0:
		return
	var environment := _environment()
	if environment == null:
		get_tree().paused = true
		_send_error(pending_step_id, "bad_request", "The environment scene is unavailable.")
		pending_step_id = -1
		return
	# The first call of a step sees the state the last frame already holds.
	if recording["enabled"] and step_advanced:
		_record_frame(environment)
	step_advanced = true
	if pending_step_ticks > 0:
		pending_step_ticks -= 1
		return
	if environment.has_method("_rl_transition_ready") and not environment._rl_transition_ready():
		return
	var result: Dictionary = environment._rl_observe()
	var info: Dictionary = result.get("info", {})
	episode_finished = bool(result.get("terminated", false)) or bool(result.get("truncated", false))
	if episode_finished and recording["enabled"]:
		info["recording_request"] = recording.duplicate(true)
		info["replay"] = {
			"version": 1,
			"physics_fps": Engine.physics_ticks_per_second,
			"bodies": recorded_paths.duplicate(),
			"frames": recorded_frames.duplicate(true),
		}
	var response := {
		"type": "step_result",
		"id": pending_step_id,
		"obs": result.get("obs", []),
		"reward": result.get("reward", 0.0),
		"terminated": result.get("terminated", false),
		"truncated": result.get("truncated", false),
		"info": info,
	}
	pending_step_id = -1
	get_tree().paused = true
	_send(response)


# --- Agent mode: messages ---------------------------------------------------------------------


func _environment() -> Node:
	var scene := get_tree().current_scene
	if scene != null and scene.has_method("_rl_reset"):
		return scene
	return null


func _send_hello_if_ready() -> void:
	var environment := _environment()
	if environment == null or not environment.has_method("_rl_describe"):
		return
	var description: Dictionary = environment._rl_describe()
	if environment.has_method("_rl_replay_bodies"):
		description["recording"] = {
			"formats": RECORDING_FORMATS.duplicate(),
			"layouts": RECORDING_LAYOUTS.duplicate(),
		}
	_send({
		"type": "hello",
		"protocol_version": PROTOCOL_VERSION,
		"env": str(description.get("env", ProjectSettings.get_setting("application/config/name", "unknown"))),
		"env_version": str(description.get("env_version", "0.0.0")),
		"godot_version": Engine.get_version_info().get("string", "unknown"),
		"description": description,
	})
	hello_sent = true
	get_tree().paused = true


func _receive_messages() -> void:
	while true:
		if pending_frame_size < 0:
			if peer.get_available_bytes() < 4:
				return
			pending_frame_size = peer.get_u32()
		if peer.get_available_bytes() < pending_frame_size:
			return
		var packet := peer.get_data(pending_frame_size)
		pending_frame_size = -1
		if packet[0] != OK:
			push_error("RL bridge failed to read a request: %s" % error_string(packet[0]))
			return
		var message = JSON.parse_string((packet[1] as PackedByteArray).get_string_from_utf8())
		if typeof(message) != TYPE_DICTIONARY:
			_send_error(-1, "bad_request", "Request must be a JSON object.")
			continue
		_handle_request(message)


func _handle_request(message: Dictionary) -> void:
	var request_type := str(message.get("type", ""))
	var request_id := int(message.get("id", -1))
	var environment := _environment()
	if request_type == "close":
		_send({"type": "ok", "id": request_id})
		quit_requested = true
		return
	if environment == null:
		_send_error(request_id, "bad_request", "The environment scene is unavailable.")
		return
	match request_type:
		"reset":
			var options = message.get("options", {})
			if typeof(options) != TYPE_DICTIONARY:
				_send_error(request_id, "bad_request", "reset.options must be an object.")
				return
			var requested := _normalize_recording(options.get("recording", false), environment)
			if requested["enabled"] and not environment.has_method("_rl_replay_bodies"):
				_send_error(request_id, "bad_request", "This environment does not support recording.")
				return
			var result: Dictionary = environment._rl_reset(int(message.get("seed", 0)), options)
			reset_received = true
			episode_finished = false
			get_tree().paused = true
			_begin_recording(environment, requested)
			_send({
				"type": "reset_result",
				"id": request_id,
				"obs": result.get("obs", []),
				"info": result.get("info", {}),
			})
		"step":
			if not reset_received:
				_send_error(request_id, "not_reset", "Call reset() before step().")
				return
			if episode_finished:
				_send_error(request_id, "episode_finished", "Call reset() before step().")
				return
			if pending_step_id >= 0:
				_send_error(request_id, "bad_request", "Another step is already running.")
				return
			var action = message.get("action")
			if environment.has_method("_rl_validate_action"):
				var validation: Dictionary = environment._rl_validate_action(action)
				if not validation.is_empty():
					_send_error(
						request_id,
						str(validation.get("code", "invalid_action")),
						str(validation.get("message", "Invalid action."))
					)
					return
			environment._rl_apply_action(action)
			var description: Dictionary = environment._rl_describe()
			pending_step_id = request_id
			step_advanced = false
			pending_step_ticks = maxi(0, int(description.get("control_physics_ticks", 1)))
			get_tree().paused = false
		_:
			_send_error(request_id, "bad_request", "Unknown request type '%s'." % request_type)


func _send_error(request_id: int, code: String, message: String) -> void:
	_send({"type": "error", "id": request_id, "code": code, "message": message})


func _send(message: Dictionary) -> void:
	var payload := JSON.stringify(message).to_utf8_buffer()
	peer.put_u32(payload.size())
	peer.put_data(payload)


func _read_argument(prefix: String, default_value := "") -> String:
	for argument in OS.get_cmdline_user_args():
		if argument.begins_with(prefix):
			return argument.trim_prefix(prefix)
	return default_value


# --- Agent mode: recording --------------------------------------------------------------------


## A recording request with every field filled in. Camera names are the environment's own
## (its description's "cameras"); unknown names are dropped.
func _normalize_recording(value: Variant, environment: Node) -> Dictionary:
	if typeof(value) == TYPE_BOOL:
		if not value:
			return {"enabled": false}
		value = {}
	if typeof(value) != TYPE_DICTIONARY:
		return {"enabled": false}
	var requested := value as Dictionary
	if not bool(requested.get("enabled", true)):
		return {"enabled": false}
	var format_name := str(requested.get("format", "replay")).to_lower()
	if not RECORDING_FORMATS.has(format_name):
		format_name = "replay"
	var known: Array = []
	if environment.has_method("_rl_describe"):
		known = environment._rl_describe().get("cameras", [])
	var cameras: Array[String] = []
	var camera_values: Array = requested.get("cameras", [])
	if camera_values.is_empty() and requested.has("camera"):
		camera_values = [requested["camera"]]
	for camera_value in camera_values:
		var camera_name := str(camera_value)
		if (known.is_empty() or known.has(camera_name)) and not cameras.has(camera_name):
			cameras.append(camera_name)
	if cameras.is_empty():
		cameras.append(str(known[0]) if not known.is_empty() else "")
	var default_layout := "single" if cameras.size() == 1 else "grid"
	var layout_name := str(requested.get("layout", default_layout)).to_lower()
	if not RECORDING_LAYOUTS.has(layout_name):
		layout_name = default_layout
	var size_values: Array = requested.get("size", [1280, 720])
	if size_values.size() != 2:
		size_values = [1280, 720]
	return {
		"enabled": true,
		"format": format_name,
		"fps": clampi(int(requested.get("fps", 30)), 1, 60),
		"path": str(requested.get("path", "")),
		"cameras": cameras,
		"layout": layout_name,
		"size": [maxi(1, int(size_values[0])), maxi(1, int(size_values[1]))],
		"overlay": bool(requested.get("overlay", true)),
		"caption": str(requested.get("caption", "")),
		"initial_hold_seconds": clampf(float(requested.get("initial_hold_seconds", 2.0)), 0.0, 30.0),
		"final_hold_seconds": clampf(float(requested.get("final_hold_seconds", 0.0)), 0.0, 30.0),
	}


func _begin_recording(environment: Node, requested: Dictionary) -> void:
	recording = requested
	recorded_nodes.clear()
	recorded_paths.clear()
	recorded_frames.clear()
	if not recording["enabled"]:
		return
	var bodies: Dictionary = environment._rl_replay_bodies()
	for path in bodies:
		var node := bodies[path] as Node3D
		if node != null:
			recorded_nodes.append(node)
			recorded_paths.append(str(path))
	_record_frame(environment)


func _record_frame(environment: Node) -> void:
	var transforms: Array[Array] = []
	for node in recorded_nodes:
		var quaternion := node.global_basis.get_rotation_quaternion()
		transforms.append([
			node.global_position.x,
			node.global_position.y,
			node.global_position.z,
			quaternion.x,
			quaternion.y,
			quaternion.z,
			quaternion.w,
		])
	var frame := {"tick": recorded_frames.size(), "transforms": transforms}
	if environment.has_method("_rl_telemetry"):
		frame["telemetry"] = environment._rl_telemetry()
	recorded_frames.append(frame)


# --- Replay mode ------------------------------------------------------------------------------


func _start_replay_if_ready() -> void:
	var environment := _environment()
	if environment == null:
		return
	var replay_path := _read_argument("--rl-replay=")
	if replay_path.is_empty():
		push_error("Replay mode requires --rl-replay=<path>.")
		get_tree().quit(2)
		return
	var parsed = JSON.parse_string(FileAccess.get_file_as_string(replay_path))
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("Replay file is not a JSON object: %s" % replay_path)
		get_tree().quit(2)
		return
	replay_data = parsed
	replay_output_fps = maxi(1, int(_read_argument("--rl-output-fps=", "30")))
	environment.set_process(false)
	environment.set_physics_process(false)
	var camera_name := _read_argument("--rl-camera=", "")
	# Optional hook: the environment receives the whole take and sets up its own cameras.
	# Without it, the camera node with that name (any letter case) films the replay.
	if environment.has_method("_rl_replay_started"):
		environment._rl_replay_started(replay_data, camera_name)
	else:
		_select_camera(environment, camera_name)
	for body_path in replay_data.get("bodies", []):
		var body := environment.get_node_or_null(NodePath(str(body_path)))
		if body is RigidBody3D:
			body.freeze = true
	var layer := CanvasLayer.new()
	add_child(layer)
	var overlay_wanted := _read_argument("--rl-overlay=", "true") != "false"
	if overlay_wanted and environment.has_method("_rl_replay_overlay"):
		replay_overlay = _text_label(22)
		replay_overlay.offset_left = 20.0
		replay_overlay.offset_top = 18.0
		layer.add_child(replay_overlay)
	var caption := _read_argument("--rl-caption=", "")
	if not caption.is_empty():
		var font_size := int(_read_argument("--rl-caption-size=", "28"))
		var label := _text_label(font_size)
		label.text = caption
		label.anchor_top = 1.0
		label.anchor_bottom = 1.0
		label.offset_left = 16.0
		label.offset_top = -16.0 - 1.5 * font_size
		layer.add_child(label)
	replay_initialized = true
	_apply_replay_frame(0)


func _select_camera(environment: Node, camera_name: String) -> void:
	for camera in environment.find_children("*", "Camera3D", true, false):
		if str(camera.name).to_lower() == camera_name.to_lower():
			(camera as Camera3D).make_current()
			return


func _text_label(font_size: int) -> Label:
	var label := Label.new()
	label.add_theme_font_size_override("font_size", font_size)
	label.add_theme_color_override("font_color", Color.WHITE)
	label.add_theme_color_override("font_shadow_color", Color.BLACK)
	label.add_theme_constant_override("shadow_offset_x", 2)
	label.add_theme_constant_override("shadow_offset_y", 2)
	return label


func _advance_replay() -> void:
	var frames: Array = replay_data.get("frames", [])
	if frames.is_empty():
		get_tree().quit()
		return
	replay_frame_index += 1
	var physics_fps := maxi(1, int(replay_data.get("physics_fps", 60)))
	var source_index := int(floor(float(replay_frame_index) * float(physics_fps) / float(replay_output_fps)))
	if source_index >= frames.size():
		get_tree().quit()
		return
	_apply_replay_frame(source_index)


func _apply_replay_frame(frame_index: int) -> void:
	var environment := _environment()
	var frames: Array = replay_data.get("frames", [])
	if environment == null or frame_index < 0 or frame_index >= frames.size():
		return
	var frame: Dictionary = frames[frame_index]
	var body_paths: Array = replay_data.get("bodies", [])
	var transforms: Array = frame.get("transforms", [])
	for index in mini(body_paths.size(), transforms.size()):
		var node := environment.get_node_or_null(NodePath(str(body_paths[index]))) as Node3D
		var values: Array = transforms[index]
		if node == null or values.size() != 7:
			continue
		var quaternion := Quaternion(
			float(values[3]), float(values[4]), float(values[5]), float(values[6])
		)
		node.global_transform = Transform3D(
			Basis(quaternion),
			Vector3(float(values[0]), float(values[1]), float(values[2]))
		)
	# Optional hook, after every body is placed: for example a camera that follows a body.
	if environment.has_method("_rl_replay_frame"):
		environment._rl_replay_frame(frame_index, frame)
	if replay_overlay != null:
		replay_overlay.text = environment._rl_replay_overlay(frame.get("telemetry", {}))
