class_name BowlingPin
extends RigidBody3D

## A physical pin with stable identity and one-way standing -> down detection.

signal went_down(pin_number: int)

@export_range(1, 10, 1) var pin_number := 1
@export_range(1.0, 89.0, 1.0) var down_angle_degrees := 45.0
@export var deck_half_width := 0.70
@export var deck_near_z := -8.30
@export var deck_far_z := -10.20

var detection_armed := false
var down := false


func _physics_process(_delta: float) -> void:
	if detection_armed and not down:
		evaluate_down_state()


func reset_pin(start_transform: Transform3D) -> void:
	detection_armed = false
	down = false
	freeze = true
	transform = start_transform
	linear_velocity = Vector3.ZERO
	angular_velocity = Vector3.ZERO


func arm_detection() -> void:
	detection_armed = true


func evaluate_down_state() -> bool:
	if down:
		return true
	var up_alignment := global_transform.basis.y.normalized().dot(Vector3.UP)
	var tilted := up_alignment < cos(deg_to_rad(down_angle_degrees))
	var position_now := global_position
	var left_deck := (
		absf(position_now.x) > deck_half_width
		or position_now.z < deck_far_z
		or position_now.z > deck_near_z
		or position_now.y < 0.05
	)
	if detection_armed and (tilted or left_deck):
		down = true
		went_down.emit(pin_number)
	return down


func is_standing() -> bool:
	return not down
