extends SceneTree

## Capture the documentation pictures: the lane, the bowler and its numbered joints.
## godot --path . --resolution 1280x720 --script res://tools/capture_media.gd -- --out=DIR

class JointGuide extends Control:
	var camera: Camera3D
	var bowler: ArticulatedBowler

	func _draw() -> void:
		var font := ThemeDB.fallback_font
		var cyan := Color("71d7ed")
		draw_style_box(_panel(), Rect2(870, 25, 385, 670))
		draw_string(font, Vector2(895, 65), "THE PHYSICAL BOWLER", HORIZONTAL_ALIGNMENT_LEFT, -1, 23)
		draw_string(font, Vector2(895, 98), "13 bodies / 12 joints", HORIZONTAL_ALIGNMENT_LEFT, -1, 20)
		draw_string(font, Vector2(895, 125), "26 motor axes + release", HORIZONTAL_ALIGNMENT_LEFT, -1, 20)
		for index in ArticulatedBowler.JOINT_ORDER.size():
			var joint_name: String = ArticulatedBowler.JOINT_ORDER[index]
			var joint: Node3D = bowler.joints[joint_name]
			var point := camera.unproject_position(joint.global_position)
			draw_circle(point, 13, Color("102334"))
			draw_arc(point, 13, 0, TAU, 32, cyan, 2.0, true)
			draw_string(font, point + Vector2(-6 if index < 9 else -11, 6), str(index + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 16, cyan)
			var row := 175 + index * 32
			draw_string(font, Vector2(895, row), str(index + 1), HORIZONTAL_ALIGNMENT_RIGHT, 24, 21, cyan)
			draw_string(font, Vector2(935, row), _readable(joint_name), HORIZONTAL_ALIGNMENT_LEFT, -1, 21, cyan)
		draw_string(font, Vector2(895, 597), "Both agents control all 26 axes.", HORIZONTAL_ALIGNMENT_LEFT, -1, 18)
		draw_string(font, Vector2(895, 625), "Release is a separate command.", HORIZONTAL_ALIGNMENT_LEFT, -1, 18)
		draw_string(font, Vector2(30, 685), "Front view. Left and right are the character's own.", HORIZONTAL_ALIGNMENT_LEFT, -1, 20)

	## "ShoulderL" -> "Left shoulder"; names without a side suffix stay as they are.
	static func _readable(joint_name: String) -> String:
		var sides := {"L": "Left", "R": "Right"}
		var side := joint_name.right(1)
		if sides.has(side):
			return "%s %s" % [sides[side], joint_name.left(-1).to_lower()]
		return joint_name

	func _panel() -> StyleBoxFlat:
		var style := StyleBoxFlat.new()
		style.bg_color = Color(0.035, 0.055, 0.085, 0.94)
		style.set_corner_radius_all(14)
		return style


func _initialize() -> void:
	call_deferred("_capture")


func _capture() -> void:
	var output := _argument("--out=", "user://media")
	DirAccess.make_dir_recursive_absolute(output)
	var scene = load("res://scenes/main.tscn").instantiate()
	root.add_child(scene)
	current_scene = scene
	scene._rl_reset(42)
	scene.set_physics_process(false)
	scene.articulated_bowler.set_simulation_active(false)
	scene.get_node("HUD").hide()
	var overview := scene.get_node("Venue/InspectionCameras/Establishing") as Camera3D
	overview.make_current()
	await _save(output.path_join("environment.png"))

	var camera := Camera3D.new()
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 2.35
	scene.add_child(camera)
	# A neutral portrait backdrop and photographic fill lights make dark limbs readable.
	# These only exist in this capture process, never in the simulation scene.
	scene.get_node("Venue").hide()
	var backdrop := Environment.new()
	backdrop.background_mode = Environment.BG_COLOR
	backdrop.background_color = Color("142032")
	backdrop.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	backdrop.ambient_light_color = Color("c5d4eb")
	backdrop.ambient_light_energy = 0.6
	camera.environment = backdrop
	var anchor: Vector3 = scene.bowler_marker.global_position
	for offset in [Vector3(-1.5, 2.5, -2), Vector3(2, 1.5, -1)]:
		var light := OmniLight3D.new()
		light.position = anchor + offset
		light.omni_range = 6.0
		light.light_energy = 2.0
		scene.add_child(light)
	var target := anchor + Vector3(0, 0.95, 0)
	camera.look_at_from_position(target + Vector3(0, 0, -4), target)
	camera.make_current()
	await _save(output.path_join("bowler.png"))

	# Leave room on the right for a readable legend without changing the rig.
	target = anchor + Vector3(-0.58, 0.95, 0)
	camera.look_at_from_position(target + Vector3(0, 0, -4), target)
	var layer := CanvasLayer.new()
	scene.add_child(layer)
	var guide := JointGuide.new()
	guide.camera = camera
	guide.bowler = scene.articulated_bowler
	layer.add_child(guide)
	await _save(output.path_join("joints.png"))
	quit(0)


func _save(path: String) -> void:
	for _frame in 30:
		await process_frame
	await RenderingServer.frame_post_draw
	var result := root.get_texture().get_image().save_png(path)
	if result != OK:
		push_error("Could not save image: %s" % path)
		quit(1)
	print("captured ", path)


func _argument(prefix: String, fallback: String) -> String:
	for argument in OS.get_cmdline_user_args():
		if argument.begins_with(prefix):
			return argument.trim_prefix(prefix)
	return fallback
