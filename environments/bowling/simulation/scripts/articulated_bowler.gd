class_name ArticulatedBowler
extends Node3D

## Motor controller for the 13-body, 12-joint bowler.
## The scene owns the physical bodies and joints; this script only drives them.

signal release_requested

const BODY_ORDER := [
	"Pelvis", "Torso", "Head",
	"UpperArmL", "UpperArmR", "ForearmL", "ForearmR", "HandL", "HandR",
	"ThighL", "ThighR", "LowerLegL", "LowerLegR",
]
const JOINT_ORDER := [
	"Spine", "Neck", "ShoulderL", "ShoulderR", "ElbowL", "ElbowR",
	"WristL", "WristR", "HipL", "HipR", "KneeL", "KneeR",
]
const JOINT_LIMITS := {
	"Spine": [Vector2(-30, 30), Vector2(-25, 25), Vector2(-25, 25)],
	"Neck": [Vector2(-25, 25), Vector2(-40, 40), Vector2(-20, 20)],
	"ShoulderL": [Vector2(-100, 100), Vector2(-80, 80), Vector2(-100, 100)],
	"ShoulderR": [Vector2(-100, 100), Vector2(-80, 80), Vector2(-100, 100)],
	"ElbowL": [Vector2.ZERO, Vector2.ZERO, Vector2(0, 140)],
	"ElbowR": [Vector2.ZERO, Vector2.ZERO, Vector2(0, 140)],
	"WristL": [Vector2(-45, 45), Vector2.ZERO, Vector2(-45, 45)],
	"WristR": [Vector2(-45, 45), Vector2.ZERO, Vector2(-45, 45)],
	"HipL": [Vector2(-100, 45), Vector2(-30, 30), Vector2(-35, 35)],
	"HipR": [Vector2(-100, 45), Vector2(-30, 30), Vector2(-35, 35)],
	"KneeL": [Vector2(-5, 135), Vector2.ZERO, Vector2.ZERO],
	"KneeR": [Vector2(-5, 135), Vector2.ZERO, Vector2.ZERO],
}

@export var simulation_active := false
## Each joint is driven by the physics engine's joint motor. Every physics tick the servo asks
## the motor for a speed proportional to the angle error (critically damped at this natural
## frequency, rad/s), capped at the maximum motor speed (rad/s). The motor's force is limited to
## the joint's torque below, so gravity, inertia and contacts decide the angle actually reached.
const SERVO_FREQUENCY := 18.0
const SERVO_DAMPING_RATIO := 1.0
const MAXIMUM_MOTOR_SPEED := 12.0
## Rough adult peak torque per joint (N m).
const JOINT_TORQUE := {
	"Spine": 200.0, "Neck": 50.0, "ShoulderL": 100.0, "ShoulderR": 100.0,
	"ElbowL": 70.0, "ElbowR": 70.0, "WristL": 20.0, "WristR": 20.0,
	"HipL": 250.0, "HipR": 250.0, "KneeL": 250.0, "KneeR": 250.0,
}
## A flat sole is fused to each lower leg (there is no ankle joint), so the body stands on two
## support areas. Sole on the floor, heel 6 cm behind the shin axis, toes forward (down-lane is -Z).
const FOOT_SIZE := Vector3(0.10, 0.05, 0.26)
const FOOT_OFFSET := Vector3(0, -0.215, -0.07)
const FOOT_MASS := 1.0

@onready var bodies_root: Node3D = $Bodies
@onready var joints_root: Node3D = $Joints

var bodies: Dictionary = {}
var joints: Dictionary = {}
var initial_body_transforms: Dictionary = {}
var target_angles: Dictionary = {}
var control_channels: Array[Dictionary] = []
var joint_frames: Dictionary = {}


func _ready() -> void:
	for leg_name in ["LowerLegL", "LowerLegR"]:
		_add_flat_foot(bodies_root.get_node(leg_name))
	for child in bodies_root.get_children():
		if child is RigidBody3D:
			bodies[child.name] = child
			initial_body_transforms[child.name] = child.transform
	for child in joints_root.get_children():
		if child is Generic6DOFJoint3D:
			joints[child.name] = child
			target_angles[child.name] = Vector3.ZERO
			# Engine limits stay, except on the shoulders: their Euler order differs from the
			# servo's, and with the arm lowered the engine's decomposition nears gimbal lock and
			# fights the servo. Shoulder targets are already clamped to JOINT_LIMITS.
			for axis in ["x", "y", "z"]:
				child.set("angular_motor_%s/enabled" % axis, true)
				child.set("angular_motor_%s/target_velocity" % axis, 0.0)
				child.set("angular_motor_%s/force_limit" % axis, JOINT_TORQUE[child.name])
				# Godot's constraint angle is A relative to B; the servo measures B
				# relative to A. Asymmetric ranges must therefore be negated/swapped.
				var axis_index: int = ["x", "y", "z"].find(axis)
				var bounds: Vector2 = JOINT_LIMITS[child.name][axis_index]
				child.set("angular_limit_%s/lower_angle" % axis, deg_to_rad(-bounds.y))
				child.set("angular_limit_%s/upper_angle" % axis, deg_to_rad(-bounds.x))
				if child.name in ["ShoulderL", "ShoulderR"]:
					child.set("angular_limit_%s/enabled" % axis, false)
	for joint_name in JOINT_ORDER:
		var joint: Generic6DOFJoint3D = joints[joint_name]
		var body_a := joint.get_node(joint.node_a) as Node3D
		joint_frames[joint_name] = body_a.global_basis.orthonormalized().inverse() * joint.global_basis.orthonormalized()
	_build_control_channels()
	set_simulation_active(simulation_active)


func _physics_process(_delta: float) -> void:
	if not simulation_active:
		return
	for joint_name in JOINT_ORDER:
		_drive_joint(joints[joint_name], target_angles[joint_name])


func _build_control_channels() -> void:
	control_channels.clear()
	for joint_name in JOINT_ORDER:
		var limits: Array = JOINT_LIMITS[joint_name]
		for axis in 3:
			if limits[axis] != Vector2.ZERO:
				control_channels.append({"joint": joint_name, "axis": axis, "limits": limits[axis]})


func set_simulation_active(active: bool) -> void:
	simulation_active = active
	for body_name in bodies:
		var body: RigidBody3D = bodies[body_name]
		body.freeze = not active
		if active:
			body.sleeping = false


func reset_pose() -> void:
	set_simulation_active(false)
	for body_name in BODY_ORDER:
		var body: RigidBody3D = bodies[body_name]
		body.transform = initial_body_transforms[body_name]
		body.linear_velocity = Vector3.ZERO
		body.angular_velocity = Vector3.ZERO
	for joint_name in JOINT_ORDER:
		target_angles[joint_name] = Vector3.ZERO


func get_action_size() -> int:
	# One normalized target per enabled joint axis, followed by the release channel.
	return control_channels.size() + 1


func get_action_names() -> PackedStringArray:
	var names := PackedStringArray()
	var axis_names := ["x", "y", "z"]
	for channel in control_channels:
		names.append("%s_%s_target" % [channel["joint"], axis_names[channel["axis"]]])
	names.append("release")
	return names


func set_motor_actions(actions: Array[float]) -> void:
	if actions.size() != get_action_size():
		push_error("Expected %d bowler actions, received %d." % [get_action_size(), actions.size()])
		return
	for channel_index in control_channels.size():
		var channel := control_channels[channel_index]
		var normalized := clampf(actions[channel_index], -1.0, 1.0)
		var limits: Vector2 = channel["limits"]
		var degrees := normalized * (limits.y if normalized >= 0.0 else -limits.x)
		var target: Vector3 = target_angles[channel["joint"]]
		target[channel["axis"]] = deg_to_rad(degrees)
		target_angles[channel["joint"]] = target
	if actions[-1] > 0.0:
		release_requested.emit()


func get_observation() -> Array[float]:
	var observation: Array[float] = []
	for body_name in BODY_ORDER:
		var body: RigidBody3D = bodies[body_name]
		observation.append_array([
			body.global_position.x, body.global_position.y, body.global_position.z,
			body.linear_velocity.x, body.linear_velocity.y, body.linear_velocity.z,
			body.angular_velocity.x, body.angular_velocity.y, body.angular_velocity.z,
		])
	for joint_name in JOINT_ORDER:
		var angles := _joint_angles(joints[joint_name])
		observation.append_array([angles.x, angles.y, angles.z])
	return observation


func get_body_state() -> Dictionary:
	var state := {}
	for body_name in BODY_ORDER:
		var body: RigidBody3D = bodies[body_name]
		var quaternion := body.global_transform.basis.get_rotation_quaternion()
		state[body_name] = {
			"position": _vector3_array(body.global_position),
			"rotation": [quaternion.x, quaternion.y, quaternion.z, quaternion.w],
			"linear_velocity": _vector3_array(body.linear_velocity),
			"angular_velocity": _vector3_array(body.angular_velocity),
		}
	return state


func get_body(body_name: StringName) -> RigidBody3D:
	return bodies.get(body_name) as RigidBody3D


func _drive_joint(joint: Generic6DOFJoint3D, target: Vector3) -> void:
	var body_a := joint.get_node(joint.node_a) as RigidBody3D
	var body_b := joint.get_node(joint.node_b) as RigidBody3D
	var basis_a := body_a.global_transform.basis.orthonormalized()
	var current := basis_a.inverse() * body_b.global_transform.basis.orthonormalized()
	# Rotation that takes B from its current to its target orientation, in A's frame.
	var error := (Basis.from_euler(target) * current.inverse()).get_rotation_quaternion()
	if error.w < 0.0:
		error = -error
	var angle := error.get_angle()
	var rotation_error := error.get_axis() * angle if angle > 1e-5 else Vector3.ZERO
	# Joint axes are fixed in A. The engine motor turns A relative to B, hence the sign.
	var speed: Vector3 = joint_frames[joint.name].inverse() * _servo_speed(rotation_error)
	for axis in 3:
		joint.set("angular_motor_%s/target_velocity" % "xyz"[axis], -speed[axis])


func _servo_speed(rotation_error: Vector3) -> Vector3:
	var damping := 2.0 * SERVO_DAMPING_RATIO * SERVO_FREQUENCY
	var desired_speed := rotation_error * SERVO_FREQUENCY * SERVO_FREQUENCY / damping
	return desired_speed.limit_length(MAXIMUM_MOTOR_SPEED)


func _add_flat_foot(leg: RigidBody3D) -> void:
	var shape := BoxShape3D.new()
	shape.size = FOOT_SIZE
	var collision := CollisionShape3D.new()
	collision.name = "FootShape"
	collision.shape = shape
	collision.position = FOOT_OFFSET
	leg.add_child(collision)
	var mesh := BoxMesh.new()
	mesh.size = FOOT_SIZE
	var leg_mesh := leg.get_node("Mesh") as MeshInstance3D
	mesh.material = (leg_mesh.mesh as PrimitiveMesh).material
	var visual := MeshInstance3D.new()
	visual.name = "FootMesh"
	visual.mesh = mesh
	visual.position = FOOT_OFFSET
	leg.add_child(visual)
	# Explicit mass-weighted centre of the leg and its sole.
	leg.center_of_mass_mode = RigidBody3D.CENTER_OF_MASS_MODE_CUSTOM
	leg.center_of_mass = FOOT_OFFSET * FOOT_MASS / (leg.mass + FOOT_MASS)
	leg.mass += FOOT_MASS


func _joint_angles(joint: Generic6DOFJoint3D) -> Vector3:
	var body_a := joint.get_node(joint.node_a) as RigidBody3D
	var body_b := joint.get_node(joint.node_b) as RigidBody3D
	return (body_a.global_transform.basis.inverse() * body_b.global_transform.basis).get_euler()


func _vector3_array(value: Vector3) -> Array[float]:
	return [value.x, value.y, value.z]
