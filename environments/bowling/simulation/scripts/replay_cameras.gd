extends Node3D

## Presentation-only cameras for rendering a recorded replay. Physics is never rerun or changed.
##
## "bowler"   a close camera on the bowler's starting spot.
## "follow"   a camera that chases the ball (smoothed, so bounces do not shake the picture).
## "director" plans cuts from the whole recorded throw: the bowler until just after release,
##            then the ball down the lane, then the pins as the ball reaches the deck. A ball
##            that never travels down the lane keeps the bowler in view.
## Any other name selects one of the scene's fixed cameras (overview, side, pins).

const PELVIS_PATH := "BowlerMarker/ArticulatedBowler/Bodies/Pelvis"
const BOWLER_OFFSET := Vector3(2.7, 0.8, 2.3)
const FOLLOW_OFFSET := Vector3(0.0, 0.9, 2.8)
const FOLLOW_LOOK_AHEAD := Vector3(0.0, -0.2, -3.0)
## Fraction of the remaining distance the follow camera covers per rendered frame.
const FOLLOW_SMOOTHING := 0.25
const FOLLOW_MIN_HEIGHT := 0.6
## Seconds the bowler stays in view after letting go, so the release itself is visible.
const RELEASE_LINGER := 0.7
## The ball must get this far down the lane (foul line at z = 10) to be worth following.
const FOLLOW_MIN_TRAVEL_Z := 8.0
## Cut to the pins when the ball reaches this point (head pin at z = -9).
const PINS_CUT_Z := -5.3

var world: Node3D
var mode := "overview"
var frames: Array = []
var physics_fps := 60.0
var ball_index := -1
var bowler_camera: Camera3D
var follow_camera: Camera3D
var shots: Array[Dictionary] = []
var current_shot := ""
var follow_look := Vector3.ZERO


func setup(bowling_world: Node3D, replay: Dictionary, camera_name: String) -> void:
	world = bowling_world
	mode = camera_name
	frames = replay.get("frames", [])
	physics_fps = maxf(1.0, float(replay.get("physics_fps", 60)))
	var bodies: Array = replay.get("bodies", [])
	ball_index = bodies.find("Ball")
	var pelvis_index := bodies.find(PELVIS_PATH)
	var pelvis := Vector3(0.0, 1.0, 12.0)
	if pelvis_index >= 0 and not frames.is_empty():
		pelvis = _position(frames[0], pelvis_index)

	bowler_camera = Camera3D.new()
	bowler_camera.fov = 43.0
	add_child(bowler_camera)
	bowler_camera.look_at_from_position(pelvis + BOWLER_OFFSET, pelvis + Vector3(0.0, -0.1, 0.0))
	var light := OmniLight3D.new()
	light.light_energy = 1.5
	light.omni_range = 6.0
	add_child(light)
	light.global_position = pelvis + Vector3(0.0, 2.0, 1.5)

	follow_camera = Camera3D.new()
	follow_camera.fov = 55.0
	add_child(follow_camera)

	if mode == "director":
		_plan_shots()


func apply_frame(frame_index: int, frame: Dictionary) -> void:
	var shot := mode
	if mode == "director":
		shot = "bowler"
		for planned in shots:
			if frame_index >= int(planned["start"]):
				shot = str(planned["camera"])
	var cut := shot != current_shot
	current_shot = shot
	match shot:
		"bowler":
			bowler_camera.make_current()
		"follow":
			_update_follow(frame, cut)
			follow_camera.make_current()
		_:
			world._select_preview_camera(shot)


func _plan_shots() -> void:
	shots = [{"start": 0, "camera": "bowler"}]
	if ball_index < 0:
		return
	var release := -1
	for index in frames.size():
		if not bool(frames[index].get("telemetry", {}).get("ball_held", true)):
			release = index
			break
	if release < 0:
		return
	var travelled := false
	var pins_cut := -1
	for index in range(release, frames.size()):
		var z := _position(frames[index], ball_index).z
		travelled = travelled or z < FOLLOW_MIN_TRAVEL_Z
		if z < PINS_CUT_Z:
			pins_cut = index
			break
	if not travelled:
		return
	var follow_start := release + int(RELEASE_LINGER * physics_fps)
	if pins_cut < 0 or follow_start < pins_cut:
		shots.append({"start": follow_start, "camera": "follow"})
	if pins_cut >= 0:
		shots.append({"start": pins_cut, "camera": "pins"})


func _update_follow(frame: Dictionary, snap: bool) -> void:
	if ball_index < 0:
		return
	var ball := _position(frame, ball_index)
	var target := ball + FOLLOW_OFFSET
	target.y = maxf(target.y, FOLLOW_MIN_HEIGHT)
	var look := ball + FOLLOW_LOOK_AHEAD
	if snap:
		follow_camera.global_position = target
		follow_look = look
	else:
		follow_camera.global_position = follow_camera.global_position.lerp(target, FOLLOW_SMOOTHING)
		follow_look = follow_look.lerp(look, FOLLOW_SMOOTHING)
	follow_camera.look_at(follow_look)


func _position(frame: Dictionary, body_index: int) -> Vector3:
	var values: Array = frame.get("transforms", [])[body_index]
	return Vector3(float(values[0]), float(values[1]), float(values[2]))
