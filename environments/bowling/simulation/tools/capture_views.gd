extends SceneTree

## Renders one PNG per camera of the main scene, for inspecting the venue visuals.
##
## Needs a real renderer (not --headless):
##   godot --path . --resolution 1600x900 --script res://tools/capture_views.gd -- --out=<dir>
## Optional: --cameras=Overview,Hero (node names, default: every camera), --settle-frames=N,
## --hud to keep the HUD visible. A BallCloseUp camera framing the ball is always added.

const SCENE_PATH := "res://scenes/main.tscn"
const CAMERA_ROOTS := ["Cameras", "Venue/InspectionCameras"]


func _initialize() -> void:
	call_deferred("_run")


func _run() -> void:
	var output_dir := _argument("--out=", "user://captures")
	var wanted := _argument("--cameras=", "")
	var settle_frames := int(_argument("--settle-frames=", "24"))
	DirAccess.make_dir_recursive_absolute(output_dir)

	var scene: Node = load(SCENE_PATH).instantiate()
	root.add_child(scene)
	current_scene = scene
	var hud := scene.get_node_or_null("HUD") as CanvasLayer
	if hud != null:
		hud.visible = OS.get_cmdline_user_args().has("--hud")
	# Let the world reset, shaders compile and screen-space effects converge.
	for _frame in 30:
		await process_frame

	var cameras: Array[Camera3D] = []
	for root_path in CAMERA_ROOTS:
		var camera_root := scene.get_node_or_null(NodePath(root_path))
		if camera_root == null:
			continue
		for child in camera_root.get_children():
			if child is Camera3D and (wanted.is_empty() or wanted.split(",").has(child.name)):
				cameras.append(child)

	var ball := scene.get_node_or_null("Ball") as Node3D
	if ball != null and (wanted.is_empty() or wanted.split(",").has("BallCloseUp")):
		var close_up := Camera3D.new()
		close_up.name = "BallCloseUp"
		close_up.fov = 40.0
		scene.add_child(close_up)
		var target := ball.global_position
		close_up.look_at_from_position(target + Vector3(0.38, 0.22, 0.55), target)
		cameras.append(close_up)

	for camera in cameras:
		camera.make_current()
		for _frame in settle_frames:
			await process_frame
		var image := root.get_texture().get_image()
		var path := output_dir.path_join("%s.png" % camera.name.to_snake_case())
		image.save_png(path)
		print("captured ", path)
	quit(0)


func _argument(prefix: String, fallback: String) -> String:
	for argument in OS.get_cmdline_user_args():
		if argument.begins_with(prefix):
			return argument.trim_prefix(prefix)
	return fallback
