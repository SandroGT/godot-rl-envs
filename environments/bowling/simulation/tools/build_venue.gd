extends SceneTree

## Generates the static, visual-only bowling venue: meshes, materials and scenes.
##
## Run after tools/generate_textures.gd and a resource import (tools/build_visuals.py does all
## three). Nothing here runs in the game: the output is ordinary .res/.tres/.tscn files that
## main.tscn instances and that can be inspected or tweaked in the editor.
##
## Physics lives in main.tscn and is untouched by this tool. The visuals below are built
## around those colliders: lane top at y=0 between x=+-0.525 from z=10 (foul line) to z=-10,
## gutter floors at y=-0.07 out to x=+-0.845, approach from z=10 to z=15.

const MESH_DIR := "res://assets/generated/meshes/"
const MATERIAL_DIR := "res://assets/generated/materials/"
const TEXTURE_DIR := "res://assets/generated/textures/"
const SCENE_DIR := "res://scenes/venue/"

const LANE_HALF_WIDTH := 0.525
const BOARD_WIDTH := 1.05 / 39.0
const GUTTER_OUTER := 0.845
const GUTTER_FLOOR := -0.07
const LANE_PITCH := 1.9
const LANE_INDICES := [-2, -1, 0, 1, 2]
const MAIN_LANE_NUMBER := 8
const FOUL_Z := 10.0
const LANE_END_Z := -10.0
const DECK_Z := -8.0
const APPROACH_END_Z := 15.2
const ROOM_HALF_WIDTH := 5.1
const BACK_WALL_Z := 22.0
const CEILING_Y := 4.2
const MASK_FRONT_Z := -8.25
const MASK_DEPTH := 0.3
const MASK_BOTTOM := 0.95
const MASK_TOP := 1.95
const CURTAIN_Z := -10.55
const PIT_FLOOR := -0.32
const FEET := 0.3048
const PIN_RACK := [
	Vector2(0.0, -9.0), Vector2(-0.15, -9.26), Vector2(0.15, -9.26),
	Vector2(-0.3, -9.52), Vector2(0.0, -9.52), Vector2(0.3, -9.52),
	Vector2(-0.45, -9.78), Vector2(-0.15, -9.78), Vector2(0.15, -9.78), Vector2(0.45, -9.78),
]
const PIN_CENTER_Y := 0.1905

var materials := {}
var meshes := {}


func _initialize() -> void:
	for directory in [MESH_DIR, MATERIAL_DIR, SCENE_DIR]:
		DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(directory))
	_build_materials()
	_build_meshes()
	_build_prop_scenes()
	_build_alley()
	quit(0)


# --------------------------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------------------------

func _build_materials() -> void:
	var wood: Texture2D = load(TEXTURE_DIR + "lane_wood_albedo.png")
	var lane_shader: Shader = load("res://assets/shaders/lane_wood.gdshader")
	var ball_shader: Shader = load("res://assets/shaders/bowling_ball.gdshader")

	var lane := ShaderMaterial.new()
	lane.shader = lane_shader
	lane.set_shader_parameter("wood_albedo", wood)
	lane.set_shader_parameter("uv_scale", Vector2(1.0, 0.1))
	_save_material("lane_wood", lane)

	var approach := ShaderMaterial.new()
	approach.shader = lane_shader
	approach.set_shader_parameter("wood_albedo", wood)
	approach.set_shader_parameter("tint", Color(0.93, 0.88, 0.82))
	approach.set_shader_parameter("uv_scale", Vector2(1.0, 0.1))
	approach.set_shader_parameter("oil_amount", 0.0)
	approach.set_shader_parameter("dry_roughness", 0.34)
	_save_material("approach_wood", approach)

	_save_material("lane_marking", _standard(Color(0.07, 0.025, 0.012), 0.22, 0.0, 0.8))
	_save_material("foul_line", _standard(Color(0.012, 0.012, 0.014), 0.3, 0.0, 0.5))
	_save_material("gutter", _standard(Color(0.075, 0.08, 0.09), 0.26, 0.6))
	_save_material("capping", _standard(Color(0.018, 0.018, 0.022), 0.42, 0.1, 0.4))
	_save_material("kickback", _standard(Color(0.025, 0.022, 0.032), 0.7))
	_save_material("black_matte", _standard(Color(0.008, 0.008, 0.01), 0.95))
	_save_material("curtain", _standard(Color(0.012, 0.011, 0.014), 1.0))
	_save_material("wall", _standard(Color(0.05, 0.042, 0.075), 0.85))
	_save_material("wall_panel", _standard(Color(0.11, 0.07, 0.05), 0.55, 0.0, 0.2))
	_save_material("ceiling", _standard(Color(0.018, 0.018, 0.024), 0.9))
	_save_material("chrome", _standard(Color(0.85, 0.86, 0.9), 0.14, 1.0))
	_save_material("dark_plastic", _standard(Color(0.025, 0.025, 0.03), 0.35, 0.0, 0.3))
	_save_material("vinyl_teal", _standard(Color(0.0, 0.33, 0.4), 0.32, 0.0, 0.6))
	_save_material("vinyl_orange", _standard(Color(0.85, 0.3, 0.04), 0.32, 0.0, 0.6))
	_save_material("table_top", _standard(Color(0.9, 0.88, 0.84), 0.25, 0.0, 0.4))

	var pin_white := _standard(Color(0.93, 0.915, 0.875), 0.2, 0.0, 1.0)
	pin_white.clearcoat_roughness = 0.08
	_save_material("pin_white", pin_white)
	var pin_red := _standard(Color(0.72, 0.02, 0.03), 0.22, 0.0, 1.0)
	pin_red.clearcoat_roughness = 0.08
	_save_material("pin_red", pin_red)

	var carpet := _standard(Color.WHITE, 1.0)
	carpet.albedo_texture = load(TEXTURE_DIR + "carpet_albedo.png")
	carpet.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	carpet.uv1_scale = Vector3(1.0 / 1.4, 1.0 / 1.4, 1.0)
	_save_material("carpet", carpet)

	var masking := _standard(Color.WHITE, 0.6)
	masking.albedo_texture = load(TEXTURE_DIR + "masking_panel.png")
	masking.emission_enabled = true
	masking.emission_texture = masking.albedo_texture
	masking.emission_energy_multiplier = 0.55
	_save_material("masking_panel", masking)

	var screen := _standard(Color.BLACK, 0.15)
	screen.emission_enabled = true
	screen.emission_texture = load(TEXTURE_DIR + "scoreboard.png")
	screen.emission_energy_multiplier = 1.1
	_save_material("score_screen", screen)

	_save_material("neon_cyan", _emissive(Color(0.1, 0.85, 1.0), 6.0))
	_save_material("neon_pink", _emissive(Color(1.0, 0.15, 0.55), 6.0))
	_save_material("neon_orange", _emissive(Color(1.0, 0.45, 0.08), 5.0))
	_save_material("light_panel", _emissive(Color(1.0, 0.86, 0.68), 4.0))
	_save_material("cove_light", _emissive(Color(0.55, 0.45, 1.0), 2.2))
	_save_material("deck_light", _emissive(Color(1.0, 0.95, 0.88), 3.0))

	var ball_styles := {
		"ball_house": [Color(0.06, 0.1, 0.5), Color(0.5, 0.18, 0.85), Color(0.8, 0.9, 1.0), 0.0],
		"ball_ruby": [Color(0.4, 0.01, 0.04), Color(0.95, 0.2, 0.12), Color(1.0, 0.8, 0.45), 3.0],
		"ball_emerald": [Color(0.01, 0.22, 0.12), Color(0.1, 0.7, 0.4), Color(0.85, 1.0, 0.75), 7.0],
		"ball_amber": [Color(0.5, 0.14, 0.01), Color(1.0, 0.62, 0.08), Color(1.0, 0.95, 0.65), 11.0],
		"ball_onyx": [Color(0.03, 0.03, 0.035), Color(0.35, 0.35, 0.4), Color(0.9, 0.9, 0.95), 17.0],
		"ball_teal": [Color(0.0, 0.2, 0.26), Color(0.1, 0.72, 0.8), Color(1.0, 0.45, 0.85), 23.0],
	}
	for style_name in ball_styles:
		var values: Array = ball_styles[style_name]
		var ball := ShaderMaterial.new()
		ball.shader = ball_shader
		ball.set_shader_parameter("base_color", values[0])
		ball.set_shader_parameter("swirl_color", values[1])
		ball.set_shader_parameter("vein_color", values[2])
		ball.set_shader_parameter("pattern_seed", values[3])
		_save_material(style_name, ball)


func _standard(color: Color, roughness: float, metallic := 0.0, clearcoat := 0.0) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	material.roughness = roughness
	material.metallic = metallic
	if clearcoat > 0.0:
		material.clearcoat_enabled = true
		material.clearcoat = clearcoat
		material.clearcoat_roughness = 0.12
	return material


func _emissive(color: Color, energy: float) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = Color.BLACK
	material.emission_enabled = true
	material.emission = color
	material.emission_energy_multiplier = energy
	return material


func _save_material(material_name: String, material: Material) -> void:
	var path := MATERIAL_DIR + material_name + ".tres"
	ResourceSaver.save(material, path, ResourceSaver.FLAG_CHANGE_PATH)
	materials[material_name] = material


# --------------------------------------------------------------------------------------------
# Mesh construction helpers. Godot treats clockwise triangles as front faces; every helper
# orients triangles against an explicit outward direction so winding never has to be guessed.
# --------------------------------------------------------------------------------------------

class MeshData:
	var vertices := PackedVector3Array()
	var normals := PackedVector3Array()
	var uvs := PackedVector2Array()
	var colors := PackedColorArray()
	var indices := PackedInt32Array()
	var use_colors := false

	func add(position: Vector3, normal: Vector3, uv := Vector2.ZERO, color := Color.BLACK) -> int:
		vertices.append(position)
		normals.append(normal)
		uvs.append(uv)
		colors.append(color)
		return vertices.size() - 1

	func triangle(a: int, b: int, c: int, outward: Vector3) -> void:
		var face := (vertices[b] - vertices[a]).cross(vertices[c] - vertices[a])
		if face.dot(outward) > 0.0:
			indices.append_array([a, c, b])
		else:
			indices.append_array([a, b, c])

	func quad(a: int, b: int, c: int, d: int, outward: Vector3) -> void:
		triangle(a, b, c, outward)
		triangle(a, c, d, outward)

	func arrays() -> Array:
		var result := []
		result.resize(Mesh.ARRAY_MAX)
		result[Mesh.ARRAY_VERTEX] = vertices
		result[Mesh.ARRAY_NORMAL] = normals
		result[Mesh.ARRAY_TEX_UV] = uvs
		if use_colors:
			result[Mesh.ARRAY_COLOR] = colors
		result[Mesh.ARRAY_INDEX] = indices
		return result


func _commit(mesh_name: String, surfaces: Array) -> ArrayMesh:
	## surfaces: Array of [MeshData, material_name]
	var mesh := ArrayMesh.new()
	for surface in surfaces:
		var data: MeshData = surface[0]
		if data.indices.is_empty():
			continue
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, data.arrays())
		mesh.surface_set_material(mesh.get_surface_count() - 1, materials[surface[1]])
	var path := MESH_DIR + mesh_name + ".res"
	ResourceSaver.save(mesh, path, ResourceSaver.FLAG_CHANGE_PATH | ResourceSaver.FLAG_COMPRESS)
	meshes[mesh_name] = mesh
	return mesh


## Horizontal rectangle at height y. UV is in metres unless a scale is given.
func _add_plane(data: MeshData, x0: float, x1: float, z0: float, z1: float, y: float,
		uv_origin := Vector2.ZERO, uv_scale := Vector2.ONE, facing := Vector3.UP) -> void:
	var corners := [Vector3(x0, y, z0), Vector3(x1, y, z0), Vector3(x1, y, z1), Vector3(x0, y, z1)]
	var ids: Array[int] = []
	for corner in corners:
		var uv := (Vector2(corner.x, corner.z) - uv_origin) * uv_scale
		ids.append(data.add(corner, facing, uv))
	data.quad(ids[0], ids[1], ids[2], ids[3], facing)


## Sweeps a 2D (x, y) profile along Z. Normals are smoothed along the profile unless the
## profile repeats a point, which creates a hard edge there. Normals face away from `focus`
## for a convex profile and towards it for a concave one.
func _add_extrusion(data: MeshData, profile: Array, z0: float, z1: float, focus: Vector2, convex: bool) -> void:
	var count := profile.size()
	var distance := 0.0
	var previous_ring: Array[int] = []
	for index in count:
		var point: Vector2 = profile[index]
		if index > 0:
			distance += point.distance_to(profile[index - 1])
		var before: Vector2 = profile[maxi(index - 1, 0)]
		var after: Vector2 = profile[mini(index + 1, count - 1)]
		if index > 0 and point.is_equal_approx(profile[index - 1]):
			before = point
		if index < count - 1 and point.is_equal_approx(profile[index + 1]):
			after = point
		var tangent := (after - before).normalized()
		var normal2 := Vector2(-tangent.y, tangent.x)
		var reference := (point - focus) if convex else (focus - point)
		if normal2.dot(reference) < 0.0:
			normal2 = -normal2
		var normal := Vector3(normal2.x, normal2.y, 0.0)
		var ring: Array[int] = [
			data.add(Vector3(point.x, point.y, z0), normal, Vector2(distance, z0)),
			data.add(Vector3(point.x, point.y, z1), normal, Vector2(distance, z1)),
		]
		if not previous_ring.is_empty() and not point.is_equal_approx(profile[index - 1]):
			var segment: Vector2 = point - profile[index - 1]
			var face_normal := Vector3(-segment.y, segment.x, 0.0)
			var middle: Vector2 = (point + profile[index - 1]) * 0.5
			var face_reference := (middle - focus) if convex else (focus - middle)
			if Vector2(face_normal.x, face_normal.y).dot(face_reference) < 0.0:
				face_normal = -face_normal
			data.quad(previous_ring[0], ring[0], ring[1], previous_ring[1], face_normal)
		previous_ring = ring


## A box with rounded edges: a subdivided cube whose points are pushed onto a rounded shell.
func _add_rounded_box(data: MeshData, center: Vector3, size: Vector3, radius: float, steps := 4) -> void:
	var half := size * 0.5
	var inner := (half - Vector3.ONE * radius).max(Vector3.ZERO)
	var axes := [
		[Vector3.RIGHT, Vector3.UP, Vector3.BACK], [Vector3.LEFT, Vector3.UP, Vector3.FORWARD],
		[Vector3.UP, Vector3.RIGHT, Vector3.FORWARD], [Vector3.DOWN, Vector3.RIGHT, Vector3.BACK],
		[Vector3.BACK, Vector3.RIGHT, Vector3.UP], [Vector3.FORWARD, Vector3.LEFT, Vector3.UP],
	]
	for face in axes:
		var normal: Vector3 = face[0]
		var u_axis: Vector3 = face[1]
		var v_axis: Vector3 = face[2]
		var u_coords := _rounded_coords(absf(half.dot(u_axis)), radius, steps)
		var v_coords := _rounded_coords(absf(half.dot(v_axis)), radius, steps)
		var depth := absf(half.dot(normal))
		var grid: Array = []
		for v in v_coords:
			var row: Array[int] = []
			for u in u_coords:
				var p: Vector3 = normal * depth + u_axis * u + v_axis * v
				var clamped := p.clamp(-inner, inner)
				var offset := p - clamped
				var n := offset.normalized() if offset.length() > 0.00001 else normal
				var position := clamped + n * radius if offset.length() > 0.00001 else p
				var uv := Vector2(u / size.dot(u_axis.abs()) + 0.5, 0.5 - v / size.dot(v_axis.abs()))
				row.append(data.add(center + position, n, uv))
			grid.append(row)
		for j in v_coords.size() - 1:
			for i in u_coords.size() - 1:
				data.quad(grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i], normal)


func _rounded_coords(half: float, radius: float, steps: int) -> Array[float]:
	var r := minf(radius, half)
	var coords: Array[float] = []
	for step in steps + 1:
		coords.append(-half + r * (1.0 - cos(PI * 0.5 * step / steps)))
	for step in range(steps, -1, -1):
		var value := half - r * (1.0 - cos(PI * 0.5 * step / steps))
		if value > coords[-1] + 0.00001:
			coords.append(value)
	return coords


## Flat disc lying on the floor.
func _add_disc(data: MeshData, center: Vector3, radius: float, segments := 20) -> void:
	var middle := data.add(center, Vector3.UP, Vector2(0.5, 0.5))
	var ring: Array[int] = []
	for segment in segments:
		var angle := TAU * segment / segments
		var offset := Vector3(cos(angle), 0.0, sin(angle)) * radius
		ring.append(data.add(center + offset, Vector3.UP, Vector2(0.5 + cos(angle) * 0.5, 0.5 + sin(angle) * 0.5)))
	for segment in segments:
		data.triangle(middle, ring[segment], ring[(segment + 1) % segments], Vector3.UP)


func _add_flat_polygon(data: MeshData, points: Array, y: float) -> void:
	var ids: Array[int] = []
	for point in points:
		ids.append(data.add(Vector3(point.x, y, point.y), Vector3.UP))
	for index in range(1, ids.size() - 1):
		data.triangle(ids[0], ids[index], ids[index + 1], Vector3.UP)


# --------------------------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------------------------

func _build_meshes() -> void:
	_build_lane_meshes()
	_build_pin_mesh()
	_build_ball_mesh()


func _build_lane_meshes() -> void:
	# Lane bed: U runs across the 39 boards, V is metres from the foul line.
	var lane := MeshData.new()
	var segments := 20
	for segment in segments:
		var z0 := lerpf(FOUL_Z, LANE_END_Z, float(segment) / segments)
		var z1 := lerpf(FOUL_Z, LANE_END_Z, float(segment + 1) / segments)
		var ids: Array[int] = []
		for corner in [Vector2(-LANE_HALF_WIDTH, z0), Vector2(LANE_HALF_WIDTH, z0),
				Vector2(LANE_HALF_WIDTH, z1), Vector2(-LANE_HALF_WIDTH, z1)]:
			var uv := Vector2((corner.x + LANE_HALF_WIDTH) / 1.05, FOUL_Z - corner.y)
			ids.append(lane.add(Vector3(corner.x, 0.0, corner.y), Vector3.UP, uv))
		lane.quad(ids[0], ids[1], ids[2], ids[3], Vector3.UP)
	# The lane's end face drops into the pit.
	var end_face := MeshData.new()
	var ids: Array[int] = []
	for corner in [Vector3(-LANE_HALF_WIDTH, 0, LANE_END_Z), Vector3(LANE_HALF_WIDTH, 0, LANE_END_Z),
			Vector3(LANE_HALF_WIDTH, PIT_FLOOR, LANE_END_Z), Vector3(-LANE_HALF_WIDTH, PIT_FLOOR, LANE_END_Z)]:
		ids.append(end_face.add(corner, Vector3.FORWARD))
	end_face.quad(ids[0], ids[1], ids[2], ids[3], Vector3.FORWARD)
	_commit("lane_bed", [[lane, "lane_wood"], [end_face, "black_matte"]])

	# Approach floor spans the whole room in front of the foul line; boards line up with lane 0.
	var approach := MeshData.new()
	_add_plane(approach, -ROOM_HALF_WIDTH, ROOM_HALF_WIDTH, FOUL_Z, APPROACH_END_Z, 0.0,
		Vector2(-LANE_HALF_WIDTH, FOUL_Z), Vector2(1.0 / 1.05, 1.0))
	_commit("approach_floor", [[approach, "approach_wood"]])

	# Gutter channel (one side, local X from the lane edge outwards) with rounded walls.
	var gutter_profile: Array = []
	var width := GUTTER_OUTER - LANE_HALF_WIDTH
	var wall := 0.075
	# Inner wall falls from the lane edge, flat floor, outer wall rises to the capping.
	for step in 9:
		var angle := PI * 0.5 * step / 8.0
		gutter_profile.append(Vector2(wall * (1.0 - cos(angle)), -(-GUTTER_FLOOR) * sin(angle)))
	for step in range(0, 9):
		var angle := PI * 0.5 * step / 8.0
		gutter_profile.append(Vector2(width - wall + wall * sin(angle), GUTTER_FLOOR * cos(angle)))
	for index in gutter_profile.size():
		gutter_profile[index].x += LANE_HALF_WIDTH
	var gutter := MeshData.new()
	var gutter_focus := Vector2((LANE_HALF_WIDTH + GUTTER_OUTER) * 0.5, 0.3)
	_add_extrusion(gutter, gutter_profile, FOUL_Z, LANE_END_Z - 0.3, gutter_focus, false)
	var mirrored: Array = []
	for point in gutter_profile:
		mirrored.append(Vector2(-point.x, point.y))
	_add_extrusion(gutter, mirrored, FOUL_Z, LANE_END_Z - 0.3, Vector2(-gutter_focus.x, gutter_focus.y), false)
	_commit("gutters", [[gutter, "gutter"]])

	# Capping between two lanes' gutters: a low rounded rail, centred on local X=0.
	var capping_half := LANE_PITCH * 0.5 - GUTTER_OUTER
	var capping_profile: Array = [Vector2(-capping_half, 0.0)]
	for step in 7:
		var angle := PI * 0.5 * step / 6.0
		capping_profile.append(Vector2(-capping_half + 0.02 - 0.02 * cos(angle), 0.012 + 0.02 * sin(angle)))
	for step in 7:
		var angle := PI * 0.5 * step / 6.0
		capping_profile.append(Vector2(capping_half - 0.02 + 0.02 * sin(angle), 0.012 + 0.02 * cos(angle)))
	capping_profile.append(Vector2(capping_half, 0.0))
	var capping := MeshData.new()
	_add_extrusion(capping, capping_profile, FOUL_Z, DECK_Z, Vector2(0.0, -0.2), true)
	_commit("capping", [[capping, "capping"]])

	# Kickback wall between pin decks, rising to the masking unit, with a neon top edge.
	var kickback := MeshData.new()
	_add_rounded_box(kickback, Vector3(0, (MASK_BOTTOM + GUTTER_FLOOR) * 0.5, (DECK_Z + CURTAIN_Z) * 0.5),
		Vector3(capping_half * 2.0, MASK_BOTTOM - GUTTER_FLOOR, DECK_Z - CURTAIN_Z), 0.025, 3)
	_commit("kickback", [[kickback, "kickback"]])

	# Lane markings: targeting arrows, guide dots and range finders at regulation distances.
	var marks := MeshData.new()
	var arrow_boards := {20: 16.0, 15: 15.0, 25: 15.0, 10: 14.0, 30: 14.0, 5: 13.0, 35: 13.0}
	for board in arrow_boards:
		var x := _board_x(board)
		var tip_z: float = FOUL_Z - arrow_boards[board] * FEET
		var base_z := tip_z + 0.17
		_add_flat_polygon(marks, [
			Vector2(x, tip_z), Vector2(x + BOARD_WIDTH * 0.62, base_z), Vector2(x - BOARD_WIDTH * 0.62, base_z),
		], 0.0007)
	for board in [3, 5, 8, 11, 14, 26, 29, 32, 35, 37]:
		_add_disc(marks, Vector3(_board_x(board), 0.0007, FOUL_Z - 7.0 * FEET), 0.0075, 14)
	for board in [10, 30]:
		var x := _board_x(board)
		_add_flat_polygon(marks, [
			Vector2(x - 0.003, FOUL_Z - 40.0 * FEET), Vector2(x + 0.003, FOUL_Z - 40.0 * FEET),
			Vector2(x + 0.003, FOUL_Z - 34.0 * FEET), Vector2(x - 0.003, FOUL_Z - 34.0 * FEET),
		], 0.0007)
	for pin in PIN_RACK:
		_add_disc(marks, Vector3(pin.x, 0.0007, pin.y), 0.031, 20)
	# Approach dots at 12 and 15 feet behind the foul line.
	for distance in [12.0, 15.0]:
		for board in [3, 5, 10, 15, 20, 25, 30, 35, 37]:
			var radius := 0.012 if board == 20 else 0.009
			_add_disc(marks, Vector3(_board_x(board), 0.0007, FOUL_Z + distance * FEET), radius, 16)
	var foul := MeshData.new()
	_add_plane(foul, -GUTTER_OUTER, GUTTER_OUTER, FOUL_Z - 0.01, FOUL_Z + 0.01, 0.0009)
	_commit("lane_markings", [[marks, "lane_marking"], [foul, "foul_line"]])

	# Pleated pit curtain, one lane pitch wide.
	var curtain := MeshData.new()
	var columns := 64
	var rows := 2
	var grid: Array = []
	for row in rows + 1:
		var y := lerpf(PIT_FLOOR, MASK_BOTTOM + 0.05, float(row) / rows)
		var line: Array[int] = []
		for column in columns + 1:
			var x := lerpf(-LANE_PITCH * 0.5, LANE_PITCH * 0.5, float(column) / columns)
			var phase := x / 0.11 * TAU
			var z := 0.03 * sin(phase)
			var normal := Vector3(-0.03 * cos(phase) * TAU / 0.11, 0.0, 1.0).normalized()
			line.append(curtain.add(Vector3(x, y, z), normal, Vector2(x, y)))
		grid.append(line)
	for row in rows:
		for column in columns:
			curtain.quad(grid[row][column], grid[row][column + 1], grid[row + 1][column + 1],
				grid[row + 1][column], Vector3.BACK)
	_commit("pit_curtain", [[curtain, "curtain"]])

	# Masking unit: a rounded panel carrying the artwork, plus the valance hiding the deck light.
	var panel := MeshData.new()
	_add_rounded_box(panel, Vector3.ZERO, Vector3(LANE_PITCH - 0.03, MASK_TOP - MASK_BOTTOM, MASK_DEPTH), 0.03, 3)
	var valance := MeshData.new()
	_add_rounded_box(valance, Vector3(0, -(MASK_TOP - MASK_BOTTOM) * 0.5 - 0.02, 0.02),
		Vector3(LANE_PITCH - 0.03, 0.06, MASK_DEPTH + 0.04), 0.015, 2)
	var glow := MeshData.new()
	_add_plane(glow, -LANE_PITCH * 0.5 + 0.1, LANE_PITCH * 0.5 - 0.1, -0.08, 0.1,
		-(MASK_TOP - MASK_BOTTOM) * 0.5 - 0.0505, Vector2.ZERO, Vector2.ONE, Vector3.DOWN)
	_commit("masking_unit", [[panel, "masking_panel"], [valance, "dark_plastic"], [glow, "deck_light"]])

	var housing := MeshData.new()
	_add_rounded_box(housing, Vector3.ZERO, Vector3(0.9, 0.08, 0.3), 0.02, 2)
	var slot := MeshData.new()
	_add_plane(slot, -0.4, 0.4, -0.1, 0.1, -0.041, Vector2.ZERO, Vector2.ONE, Vector3.DOWN)
	_commit("lane_fixture", [[housing, "dark_plastic"], [slot, "light_panel"]])


func _board_x(board: int) -> float:
	## Boards are counted from the right-hand gutter, as right-handed bowlers do.
	return LANE_HALF_WIDTH - (board - 0.5) * BOARD_WIDTH


## Regulation pin, lathed from the USBC profile (inches), with the two neck stripes.
func _build_pin_mesh() -> void:
	var inches := [
		Vector2(0.0, 1.0), Vector2(0.08, 1.12), Vector2(0.375, 1.3), Vector2(0.75, 1.414),
		Vector2(1.5, 1.7), Vector2(2.25, 1.953), Vector2(3.375, 2.255), Vector2(4.5, 2.383),
		Vector2(5.875, 2.2815), Vector2(7.25, 1.8515), Vector2(8.625, 1.236), Vector2(9.375, 0.98),
		Vector2(10.0, 0.8985), Vector2(10.875, 0.975), Vector2(11.75, 1.13), Vector2(12.625, 1.24),
		Vector2(13.2, 1.268), Vector2(13.727, 1.273),
	]
	# Smooth the measured stations with Catmull-Rom, then close with the crown dome.
	var profile: Array[Vector2] = []
	for index in inches.size() - 1:
		var p0: Vector2 = inches[maxi(index - 1, 0)]
		var p1: Vector2 = inches[index]
		var p2: Vector2 = inches[index + 1]
		var p3: Vector2 = inches[mini(index + 2, inches.size() - 1)]
		for step in 6:
			var t := step / 6.0
			profile.append(0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
				+ (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t))
	for step in 17:
		var angle := PI * 0.5 * step / 16.0
		profile.append(Vector2(13.727 + 1.273 * sin(angle), 1.273 * cos(angle)))
	# Insert exact stripe boundaries so each band gets crisp edges.
	var stripes := [Vector2(8.95, 9.35), Vector2(9.7, 10.1)]
	for stripe in stripes:
		for boundary in [stripe.x, stripe.y]:
			for index in profile.size() - 1:
				if profile[index].x < boundary and profile[index + 1].x > boundary:
					var t: float = (boundary - profile[index].x) / (profile[index + 1].x - profile[index].x)
					profile.insert(index + 1, profile[index].lerp(profile[index + 1], t))
					break

	var white := MeshData.new()
	var red := MeshData.new()
	var segments := 48
	var to_metres := 0.0254
	var normals2: Array[Vector2] = []
	for index in profile.size():
		var before := profile[maxi(index - 1, 0)]
		var after := profile[mini(index + 1, profile.size() - 1)]
		var tangent := (after - before).normalized()
		normals2.append(Vector2(tangent.x, -tangent.y)) # (radial, vertical) components
	for index in profile.size() - 1:
		var middle := (profile[index].x + profile[index + 1].x) * 0.5
		var in_stripe := false
		for stripe in stripes:
			in_stripe = in_stripe or (middle > stripe.x and middle < stripe.y)
		var data := red if in_stripe else white
		var rings: Array = []
		for station in [index, index + 1]:
			var point := profile[station]
			var n2 := normals2[station]
			var ring: Array[int] = []
			for segment in segments + 1:
				var angle := TAU * segment / segments
				var radial := Vector3(cos(angle), 0.0, sin(angle))
				var position := radial * point.y * to_metres + Vector3.UP * (point.x * to_metres - PIN_CENTER_Y)
				var normal := (radial * n2.x + Vector3.UP * n2.y).normalized()
				ring.append(data.add(position, normal, Vector2(float(segment) / segments, point.x / 15.0)))
			rings.append(ring)
		for segment in segments:
			var outward := Vector3(cos(TAU * (segment + 0.5) / segments), 0.0, sin(TAU * (segment + 0.5) / segments))
			outward = (outward * normals2[index].x + Vector3.UP * normals2[index].y)
			if outward.length() < 0.001:
				outward = Vector3.UP
			data.quad(rings[0][segment], rings[0][segment + 1], rings[1][segment + 1], rings[1][segment], outward)
	var base_center := Vector3(0, -PIN_CENTER_Y, 0)
	_add_bottom_cap(white, base_center, profile[0].y * to_metres, segments)
	_commit("pin", [[white, "pin_white"], [red, "pin_red"]])


func _add_bottom_cap(data: MeshData, center: Vector3, radius: float, segments: int) -> void:
	var middle := data.add(center, Vector3.DOWN)
	var ring: Array[int] = []
	for segment in segments:
		var angle := TAU * segment / segments
		ring.append(data.add(center + Vector3(cos(angle), 0, sin(angle)) * radius, Vector3.DOWN))
	for segment in segments:
		data.triangle(middle, ring[segment], ring[(segment + 1) % segments], Vector3.DOWN)


## Cube-sphere ball (radius matches the collider) with bored thumb and finger holes.
## Vertex colour red marks hole interiors for the ball shader.
func _build_ball_mesh() -> void:
	var radius := 0.108
	var grip := Vector3(0.0, 1.0, 0.65).normalized()
	var thumb := grip.rotated(Vector3.RIGHT, deg_to_rad(28.0))
	var fingers := grip.rotated(Vector3.RIGHT, deg_to_rad(-28.0))
	var side_axis := fingers.cross(Vector3.RIGHT).normalized()
	var holes := [
		[thumb, 0.0125, 0.06],
		[fingers.rotated(side_axis, deg_to_rad(7.6)), 0.0105, 0.05],
		[fingers.rotated(side_axis, deg_to_rad(-7.6)), 0.0105, 0.05],
	]
	var data := MeshData.new()
	data.use_colors = true
	var resolution := 72
	var faces := [
		[Vector3.RIGHT, Vector3.UP, Vector3.BACK], [Vector3.LEFT, Vector3.UP, Vector3.FORWARD],
		[Vector3.UP, Vector3.RIGHT, Vector3.FORWARD], [Vector3.DOWN, Vector3.RIGHT, Vector3.BACK],
		[Vector3.BACK, Vector3.RIGHT, Vector3.UP], [Vector3.FORWARD, Vector3.LEFT, Vector3.UP],
	]
	for face in faces:
		var grid: Array = []
		for j in resolution + 1:
			var row: Array[int] = []
			for i in resolution + 1:
				# Tangent-warped cube coordinates spread vertices evenly over the sphere.
				var a := tan((float(i) / resolution * 2.0 - 1.0) * PI * 0.25)
				var b := tan((float(j) / resolution * 2.0 - 1.0) * PI * 0.25)
				var direction: Vector3 = (face[0] + face[1] * a + face[2] * b).normalized()
				var shaped := _drill(direction, radius, holes)
				row.append(data.add(shaped[0], shaped[1], Vector2.ZERO, shaped[2]))
			grid.append(row)
		var outward: Vector3 = face[0]
		for j in resolution:
			for i in resolution:
				data.quad(grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i], outward)
	_commit("ball", [[data, "ball_house"]])


func _drill(direction: Vector3, radius: float, holes: Array) -> Array:
	const WALL := 0.72
	for hole in holes:
		var axis: Vector3 = hole[0]
		var hole_radius: float = hole[1]
		var depth: float = hole[2]
		var along := direction.dot(axis)
		if along <= 0.0:
			continue
		var distance := radius * sqrt(maxf(0.0, 1.0 - along * along))
		if distance >= hole_radius:
			continue
		var t := distance / hole_radius
		var outward := direction - axis * along
		outward = outward.normalized() if outward.length() > 0.00001 else axis.cross(Vector3.RIGHT).normalized()
		var rim := sqrt(radius * radius - hole_radius * hole_radius)
		if t > WALL:
			var drop := depth * (1.0 - t) / (1.0 - WALL)
			return [axis * (rim - drop) + outward * hole_radius, -outward, Color(1, 0, 0)]
		return [axis * (rim - depth) + outward * hole_radius * t / WALL, axis, Color(1, 0, 0)]
	return [direction * radius, direction, Color(0, 0, 0)]


# --------------------------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------------------------

func _node(parent: Node, type: Variant, node_name: String, transform := Transform3D.IDENTITY) -> Node:
	var node: Node = type.new()
	node.name = node_name
	if node is Node3D:
		node.transform = transform
	parent.add_child(node)
	return node


func _mesh(parent: Node, node_name: String, mesh: Mesh, transform := Transform3D.IDENTITY,
		material_name := "") -> MeshInstance3D:
	var instance: MeshInstance3D = _node(parent, MeshInstance3D, node_name, transform)
	instance.mesh = mesh
	if not material_name.is_empty():
		instance.material_override = materials[material_name]
	return instance


func _box(parent: Node, node_name: String, center: Vector3, size: Vector3, material_name: String) -> MeshInstance3D:
	var box := BoxMesh.new()
	box.size = size
	box.material = materials[material_name]
	return _mesh(parent, node_name, box, Transform3D(Basis.IDENTITY, center))


func _rounded(parent: Node, node_name: String, center: Vector3, size: Vector3, radius: float,
		material_name: String, mesh_name := "") -> MeshInstance3D:
	var data := MeshData.new()
	_add_rounded_box(data, Vector3.ZERO, size, radius, 3)
	var mesh: ArrayMesh
	if mesh_name.is_empty():
		mesh = ArrayMesh.new()
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, data.arrays())
		mesh.surface_set_material(0, materials[material_name])
	else:
		mesh = _commit(mesh_name, [[data, material_name]])
	return _mesh(parent, node_name, mesh, Transform3D(Basis.IDENTITY, center))


func _look(position: Vector3, target: Vector3) -> Transform3D:
	var up := Vector3.UP if absf((target - position).normalized().y) < 0.99 else Vector3.BACK
	return Transform3D(Basis.looking_at(target - position, up), position)


func _spot(parent: Node, node_name: String, position: Vector3, target: Vector3, color: Color,
		energy: float, light_range: float, angle: float, shadows := false) -> SpotLight3D:
	var light: SpotLight3D = _node(parent, SpotLight3D, node_name, _look(position, target))
	light.light_color = color
	light.light_energy = energy
	light.spot_range = light_range
	light.spot_angle = angle
	light.spot_angle_attenuation = 0.8
	light.spot_attenuation = 1.2
	light.shadow_enabled = shadows
	light.shadow_blur = 1.5
	return light


func _label(parent: Node, node_name: String, text: String, transform: Transform3D, font_size: int,
		color: Color, pixel_size := 0.004) -> Label3D:
	var label: Label3D = _node(parent, Label3D, node_name, transform)
	label.text = text
	label.font_size = font_size
	label.outline_size = 0
	label.pixel_size = pixel_size
	label.modulate = color
	label.shaded = false
	label.double_sided = false
	return label


func _neon_text(parent: Node, node_name: String, text: String, position: Vector3, height: float,
		material_name: String) -> MeshInstance3D:
	var text_mesh := TextMesh.new()
	text_mesh.text = text
	text_mesh.font_size = 64
	text_mesh.pixel_size = height / 64.0
	text_mesh.depth = 0.03
	text_mesh.curve_step = 1.0
	text_mesh.material = materials[material_name]
	return _mesh(parent, node_name, text_mesh, Transform3D(Basis(Vector3.UP, PI), position))


func _save_scene(root: Node, path: String) -> PackedScene:
	_assign_owner(root, root)
	var packed := PackedScene.new()
	var error := packed.pack(root)
	if error != OK:
		push_error("Could not pack %s: %s" % [path, error])
	ResourceSaver.save(packed, path)
	print("scene ", path)
	root.free()
	return load(path)


func _assign_owner(node: Node, owner: Node) -> void:
	for child in node.get_children():
		child.owner = owner
		if child.scene_file_path.is_empty():
			_assign_owner(child, owner)


func _instance(parent: Node, scene: PackedScene, node_name: String, transform := Transform3D.IDENTITY) -> Node3D:
	var instance: Node3D = scene.instantiate(PackedScene.GEN_EDIT_STATE_INSTANCE)
	instance.name = node_name
	instance.transform = transform
	parent.add_child(instance)
	return instance


var ball_return_scene: PackedScene
var monitor_scene: PackedScene
var settee_scene: PackedScene
var pin_decor_scene: PackedScene


func _build_prop_scenes() -> void:
	# Standing decorative pin for the neighbouring lanes (no physics).
	var pin := Node3D.new()
	pin.name = "PinDecor"
	_mesh(pin, "Mesh", meshes["pin"], Transform3D(Basis.IDENTITY, Vector3(0, PIN_CENTER_Y, 0)))
	pin_decor_scene = _save_scene(pin, SCENE_DIR + "pin_decor.tscn")

	# Ball return: pedestal, hood where balls emerge, chrome rack with a few house balls.
	var ball_return := Node3D.new()
	ball_return.name = "BallReturn"
	_rounded(ball_return, "Pedestal", Vector3(0, 0.16, 0.45), Vector3(0.5, 0.32, 1.5), 0.06, "dark_plastic", "ball_return_pedestal")
	var hood_mesh := CylinderMesh.new()
	hood_mesh.top_radius = 0.3
	hood_mesh.bottom_radius = 0.3
	hood_mesh.height = 0.5
	hood_mesh.radial_segments = 48
	hood_mesh.material = materials["dark_plastic"]
	_mesh(ball_return, "Hood", hood_mesh, Transform3D(Basis(Vector3.BACK, PI * 0.5), Vector3(0, 0.3, 0)))
	var ring := TorusMesh.new()
	ring.inner_radius = 0.285
	ring.outer_radius = 0.315
	ring.rings = 48
	ring.ring_segments = 8
	ring.material = materials["neon_cyan"]
	_mesh(ball_return, "HoodGlow", ring, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 0.3, -0.25)))
	var rail := CylinderMesh.new()
	rail.top_radius = 0.012
	rail.bottom_radius = 0.012
	rail.height = 1.0
	rail.material = materials["chrome"]
	for side in [-1.0, 1.0]:
		_mesh(ball_return, "Rail%s" % ("L" if side < 0 else "R"), rail,
			Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(side * 0.07, 0.34, 0.68)))
	var styles := ["ball_ruby", "ball_emerald", "ball_amber", "ball_teal"]
	for index in styles.size():
		var ball := _mesh(ball_return, "Ball%d" % (index + 1), meshes["ball"],
			Transform3D(Basis(Vector3.UP, 0.9 + 1.7 * index), Vector3(0, 0.34 + 0.07, 0.32 + index * 0.225)),
			styles[index])
		ball.name = "Ball%d" % (index + 1)
	ball_return_scene = _save_scene(ball_return, SCENE_DIR + "ball_return.tscn")

	# Twin scoring monitors hanging from the ceiling, facing the seating area (+Z).
	var monitor := Node3D.new()
	monitor.name = "ScoringMonitors"
	var pole := CylinderMesh.new()
	pole.top_radius = 0.025
	pole.bottom_radius = 0.025
	pole.height = 1.0
	pole.material = materials["chrome"]
	_mesh(monitor, "Pole", pole, Transform3D(Basis.IDENTITY, Vector3(0, 0.5, 0)))
	_box(monitor, "Bracket", Vector3(0, 0.0, 0), Vector3(1.9, 0.05, 0.05), "dark_plastic")
	for side in [-1.0, 1.0]:
		var screen_root: Node3D = _node(monitor, Node3D, "Screen%s" % ("L" if side < 0 else "R"),
			Transform3D(Basis(Vector3.RIGHT, deg_to_rad(-12.0)), Vector3(side * 0.48, -0.32, 0.0)))
		_rounded(screen_root, "Bezel", Vector3.ZERO, Vector3(0.92, 0.54, 0.06), 0.02, "dark_plastic", "monitor_bezel")
		var screen := QuadMesh.new()
		screen.size = Vector2(0.86, 0.484)
		screen.material = materials["score_screen"]
		_mesh(screen_root, "Display", screen, Transform3D(Basis.IDENTITY, Vector3(0, 0, 0.031)))
	monitor_scene = _save_scene(monitor, SCENE_DIR + "scoring_monitors.tscn")

	# Settee: two vinyl benches facing the lanes around a small scoring table.
	var settee := Node3D.new()
	settee.name = "Settee"
	for bench in 2:
		var x := -0.6 if bench == 0 else 0.6
		var vinyl := "vinyl_teal" if bench == 0 else "vinyl_orange"
		var bench_root: Node3D = _node(settee, Node3D, "Bench%d" % (bench + 1), Transform3D(Basis.IDENTITY, Vector3(x, 0, 0)))
		_rounded(bench_root, "Base", Vector3(0, 0.2, 0), Vector3(1.1, 0.4, 0.6), 0.04, "dark_plastic", "settee_base")
		_rounded(bench_root, "Seat", Vector3(0, 0.46, -0.02), Vector3(1.08, 0.14, 0.58), 0.06, vinyl, "settee_seat_" + vinyl)
		_rounded(bench_root, "Back", Vector3(0, 0.78, 0.25), Vector3(1.08, 0.62, 0.14), 0.06, vinyl, "settee_back_" + vinyl)
	var table_top := CylinderMesh.new()
	table_top.top_radius = 0.32
	table_top.bottom_radius = 0.32
	table_top.height = 0.04
	table_top.material = materials["table_top"]
	_mesh(settee, "TableTop", table_top, Transform3D(Basis.IDENTITY, Vector3(0, 0.72, -0.85)))
	var table_leg := CylinderMesh.new()
	table_leg.top_radius = 0.04
	table_leg.bottom_radius = 0.18
	table_leg.height = 0.7
	table_leg.material = materials["chrome"]
	_mesh(settee, "TableLeg", table_leg, Transform3D(Basis.IDENTITY, Vector3(0, 0.35, -0.85)))
	settee_scene = _save_scene(settee, SCENE_DIR + "settee.tscn")


func _build_alley() -> void:
	var root := Node3D.new()
	root.name = "Venue"
	_build_environment(root)
	var lanes: Node3D = _node(root, Node3D, "Lanes")
	for lane_index in LANE_INDICES:
		_build_lane(lanes, lane_index)
	_build_dividers(root)
	_build_room(root)
	_build_props(root)
	_build_room_lights(root)
	_build_inspection_cameras(root)
	_save_scene(root, SCENE_DIR + "bowling_alley.tscn")


func _build_environment(root: Node3D) -> void:
	var environment := Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color(0.01, 0.01, 0.018)
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.ambient_light_color = Color(0.32, 0.3, 0.42)
	environment.ambient_light_energy = 0.4
	environment.reflected_light_source = Environment.REFLECTION_SOURCE_BG
	environment.tonemap_mode = Environment.TONE_MAPPER_AGX
	environment.tonemap_exposure = 1.0
	environment.ssr_enabled = true
	environment.ssr_max_steps = 96
	environment.ssr_fade_in = 0.1
	environment.ssr_fade_out = 2.0
	environment.ssr_depth_tolerance = 0.3
	environment.ssao_enabled = true
	environment.ssao_radius = 0.6
	environment.ssao_intensity = 1.6
	environment.glow_enabled = true
	environment.glow_intensity = 0.7
	environment.glow_bloom = 0.04
	environment.glow_hdr_threshold = 1.1
	environment.glow_blend_mode = Environment.GLOW_BLEND_MODE_SOFTLIGHT
	# A faint haze makes the light cones readable without flattening the contrast.
	environment.volumetric_fog_enabled = true
	environment.volumetric_fog_density = 0.006
	environment.volumetric_fog_albedo = Color(0.8, 0.8, 0.9)
	environment.volumetric_fog_length = 40.0
	environment.volumetric_fog_ambient_inject = 0.0
	environment.adjustment_enabled = true
	environment.adjustment_contrast = 1.06
	environment.adjustment_saturation = 1.08
	ResourceSaver.save(environment, MATERIAL_DIR + "venue_environment.tres", ResourceSaver.FLAG_CHANGE_PATH)
	var world: WorldEnvironment = _node(root, WorldEnvironment, "WorldEnvironment")
	world.environment = environment

	# Box-projected probe gives the oiled lane believable reflections of the room.
	var probe: ReflectionProbe = _node(root, ReflectionProbe, "LaneReflections",
		Transform3D(Basis.IDENTITY, Vector3(0, 1.0, 4.0)))
	probe.size = Vector3(ROOM_HALF_WIDTH * 2.0, CEILING_Y + 0.8, BACK_WALL_Z - LANE_END_Z + 1.5)
	probe.origin_offset = Vector3(0, 1.0, 2.0)
	probe.box_projection = true
	probe.interior = true
	probe.enable_shadows = true
	probe.ambient_mode = ReflectionProbe.AMBIENT_COLOR
	probe.ambient_color = Color(0.06, 0.055, 0.08)
	probe.update_mode = ReflectionProbe.UPDATE_ONCE


func _build_lane(lanes: Node3D, lane_index: int) -> void:
	var x := lane_index * LANE_PITCH
	var number := MAIN_LANE_NUMBER + lane_index
	var lane: Node3D = _node(lanes, Node3D, "Lane%02d" % number, Transform3D(Basis.IDENTITY, Vector3(x, 0, 0)))
	_mesh(lane, "Bed", meshes["lane_bed"])
	_mesh(lane, "Gutters", meshes["gutters"])
	_mesh(lane, "Markings", meshes["lane_markings"])
	_mesh(lane, "Curtain", meshes["pit_curtain"], Transform3D(Basis.IDENTITY, Vector3(0, 0, CURTAIN_Z)))
	var mask_center := Vector3(0, (MASK_TOP + MASK_BOTTOM) * 0.5, MASK_FRONT_Z - MASK_DEPTH * 0.5)
	_mesh(lane, "MaskingUnit", meshes["masking_unit"], Transform3D(Basis.IDENTITY, mask_center))
	_label(lane, "LaneNumber", str(number),
		Transform3D(Basis.IDENTITY, Vector3(0.62, MASK_TOP - 0.2, MASK_FRONT_Z + 0.002)), 96, Color(1.0, 0.92, 0.75), 0.0035)

	# The deck light hides inside the masking unit and floods the pins: the brightest thing
	# on the lane, which pulls the eye (and the camera) to the rack.
	var main_lane := lane_index == 0
	var deck_light := _spot(lane, "DeckLight", Vector3(0, MASK_BOTTOM - 0.12, MASK_FRONT_Z - 0.1), Vector3(0, 0.0, -9.2),
		Color(1.0, 0.96, 0.9), 6.5, 4.0, 62.0, true)
	deck_light.spot_angle_attenuation = 0.45
	deck_light.light_size = 0.12
	# Lane lights mounted in the soffit above the foul line, washing down the lane.
	_spot(lane, "LaneWash", Vector3(0, 3.28, 9.35), Vector3(0, 0, -3.0), Color(1.0, 0.95, 0.9), 3.0, 26.0, 14.0, main_lane)
	# Ceiling lane fixtures: an even wash down the middle of the lane, visible as glowing slots.
	for z in [6.0, 1.0, -4.0]:
		var fixture := "LaneLight_%s" % str(int(z)).replace("-", "m")
		_mesh(lane, fixture + "_Housing", meshes["lane_fixture"], Transform3D(Basis.IDENTITY, Vector3(0, CEILING_Y - 0.06, z)))
		_spot(lane, fixture, Vector3(0, CEILING_Y - 0.12, z), Vector3(0, 0, z - 0.6), Color(1.0, 0.95, 0.9),
			2.2, 10.0, 58.0, main_lane and z < 2.0)
	# Uplight washing the header wall above the masking unit.
	_spot(lane, "HeaderWash", Vector3(0, MASK_TOP + 0.05, MASK_FRONT_Z - 0.05), Vector3(0, CEILING_Y, MASK_FRONT_Z - MASK_DEPTH - 0.05),
		Color(0.55, 0.3, 1.0) if lane_index % 2 == 0 else Color(0.2, 0.45, 1.0), 3.0, 3.0, 50.0)

	if lane_index != 0:
		var pins: Node3D = _node(lane, Node3D, "DecorPins")
		var standing := range(1, 11)
		if lane_index == 1:
			standing = [7, 10]  # someone just left a 7-10 split
		for pin_number in standing:
			var spot: Vector2 = PIN_RACK[pin_number - 1]
			_instance(pins, pin_decor_scene, "Pin_%02d" % pin_number, Transform3D(Basis.IDENTITY, Vector3(spot.x, 0, spot.y)))
		if lane_index == 1:
			# Felled pins lying in the pit behind the deck.
			for fallen in 4:
				var basis := Basis(Vector3.FORWARD, PI * 0.5).rotated(Vector3.UP, 0.7 + fallen * 1.3)
				_instance(pins, pin_decor_scene, "Fallen%d" % fallen,
					Transform3D(basis, Vector3(-0.5 + fallen * 0.33, PIT_FLOOR + 0.06, -10.3 - (fallen % 2) * 0.12)))


func _build_dividers(root: Node3D) -> void:
	var dividers: Node3D = _node(root, Node3D, "Dividers")
	for boundary in range(-3, 3):
		var x := (boundary + 0.5) * LANE_PITCH
		var divider: Node3D = _node(dividers, Node3D, "Divider%d" % (boundary + 3), Transform3D(Basis.IDENTITY, Vector3(x, 0, 0)))
		_mesh(divider, "Capping", meshes["capping"])
		_mesh(divider, "Kickback", meshes["kickback"])
		# Vertical neon edge framing each pin deck.
		var strip := BoxMesh.new()
		strip.size = Vector3(0.014, MASK_BOTTOM - 0.05, 0.014)
		strip.material = materials["neon_cyan"]
		_mesh(divider, "KickbackGlow", strip, Transform3D(Basis.IDENTITY,
			Vector3(0, (MASK_BOTTOM - 0.05) * 0.5 + 0.02, DECK_Z + 0.004)))


func _build_room(root: Node3D) -> void:
	var room: Node3D = _node(root, Node3D, "Room")
	var length := BACK_WALL_Z - (MASK_FRONT_Z - 2.6)
	var mid_z := (BACK_WALL_Z + MASK_FRONT_Z - 2.6) * 0.5
	_mesh(room, "Approach", meshes["approach_floor"])
	var carpet := MeshData.new()
	_add_plane(carpet, -ROOM_HALF_WIDTH, ROOM_HALF_WIDTH, APPROACH_END_Z, BACK_WALL_Z, 0.0)
	_mesh(room, "Carpet", _commit("carpet_floor", [[carpet, "carpet"]]))
	_box(room, "ApproachEdge", Vector3(0, 0.004, APPROACH_END_Z), Vector3(ROOM_HALF_WIDTH * 2.0, 0.008, 0.05), "chrome")
	_box(room, "PitFloor", Vector3(0, PIT_FLOOR - 0.05, -10.4), Vector3(ROOM_HALF_WIDTH * 2.0, 0.1, 1.2), "black_matte")
	_box(room, "PitBack", Vector3(0, 0.6, CURTAIN_Z - 0.1), Vector3(ROOM_HALF_WIDTH * 2.0, 2.0, 0.1), "black_matte")
	_box(room, "DeckCeiling", Vector3(0, MASK_BOTTOM + 0.03, (MASK_FRONT_Z + CURTAIN_Z) * 0.5 - 0.15),
		Vector3(ROOM_HALF_WIDTH * 2.0, 0.06, MASK_FRONT_Z - CURTAIN_Z), "black_matte")
	_box(room, "Header", Vector3(0, (MASK_TOP + CEILING_Y) * 0.5, MASK_FRONT_Z - MASK_DEPTH - 0.05),
		Vector3(ROOM_HALF_WIDTH * 2.0, CEILING_Y - MASK_TOP, 0.1), "wall")
	_box(room, "HeaderGlow", Vector3(0, MASK_TOP + 0.03, MASK_FRONT_Z - 0.02), Vector3(ROOM_HALF_WIDTH * 2.0, 0.02, 0.02), "neon_pink")
	_box(room, "Ceiling", Vector3(0, CEILING_Y + 0.05, mid_z), Vector3(ROOM_HALF_WIDTH * 2.0 + 0.4, 0.1, length), "ceiling")
	# Cove strips over the lane dividers give the dark ceiling depth and lead the eye down-lane.
	for boundary in range(-3, 3):
		var cove_x := (boundary + 0.5) * LANE_PITCH
		_box(room, "CeilingCove%d" % (boundary + 3), Vector3(cove_x, CEILING_Y - 0.015, (9.3 + MASK_FRONT_Z) * 0.5),
			Vector3(0.03, 0.02, 9.3 - MASK_FRONT_Z - 0.6), "cove_light")
	_box(room, "BackWall", Vector3(0, CEILING_Y * 0.5, BACK_WALL_Z + 0.1), Vector3(ROOM_HALF_WIDTH * 2.0 + 0.4, CEILING_Y, 0.2), "wall")
	for side in [-1.0, 1.0]:
		var label := "L" if side < 0 else "R"
		var wall_x: float = side * (ROOM_HALF_WIDTH + 0.1)
		_box(room, "Wall" + label, Vector3(wall_x, CEILING_Y * 0.5, mid_z), Vector3(0.2, CEILING_Y, length), "wall")
		_box(room, "Wainscot" + label, Vector3(side * (ROOM_HALF_WIDTH - 0.01), 0.55, mid_z),
			Vector3(0.04, 1.1, length), "wall_panel")
		_box(room, "WallGlow" + label, Vector3(side * (ROOM_HALF_WIDTH - 0.035), 1.12, mid_z),
			Vector3(0.015, 0.02, length), "neon_cyan" if side < 0 else "neon_orange")
		# Gutter-side filler between the outermost capping and the wall.
		_box(room, "OuterDeck" + label, Vector3(side * (ROOM_HALF_WIDTH - 0.06), -0.02, (FOUL_Z + CURTAIN_Z) * 0.5),
			Vector3(0.12, 0.04, FOUL_Z - CURTAIN_Z), "capping")
	# Soffit over the foul line hides the lane wash lights; its glowing edge frames the lanes.
	_box(room, "Soffit", Vector3(0, 3.75, 9.9), Vector3(ROOM_HALF_WIDTH * 2.0, 0.9, 1.2), "wall")
	_box(room, "SoffitGlow", Vector3(0, 3.32, 9.27), Vector3(ROOM_HALF_WIDTH * 2.0, 0.025, 0.025), "neon_pink")

	# Neon signage on the back wall, seen from the lanes. TextMesh keeps it real geometry so
	# the emissive material drives the glow.
	_neon_text(room, "SignBowl", "BOWL", Vector3(-0.95, 2.95, BACK_WALL_Z - 0.03), 0.75, "neon_pink")
	_neon_text(room, "SignLanes", "RL  LANES", Vector3(-0.95, 2.32, BACK_WALL_Z - 0.03), 0.32, "neon_cyan")
	_box(room, "BackWainscot", Vector3(0, 0.55, BACK_WALL_Z - 0.02), Vector3(ROOM_HALF_WIDTH * 2.0, 1.1, 0.04), "wall_panel")
	_box(room, "BackGlow", Vector3(0, 1.12, BACK_WALL_Z - 0.045), Vector3(ROOM_HALF_WIDTH * 2.0, 0.02, 0.015), "neon_orange")


func _build_props(root: Node3D) -> void:
	var props: Node3D = _node(root, Node3D, "Props")
	# Ball returns sit between lane pairs; lane 10's shares the wall side.
	for x in [-2.85, 0.95, 4.75]:
		_instance(props, ball_return_scene, "BallReturn_%s" % _x_label(x), Transform3D(Basis.IDENTITY, Vector3(x, 0, 15.5)))
	for x in [-2.85, 0.95, 3.8]:
		_instance(props, monitor_scene, "Monitors_%s" % _x_label(x), Transform3D(Basis.IDENTITY, Vector3(x, 3.25, 15.2)))
		_instance(props, settee_scene, "Settee_%s" % _x_label(x), Transform3D(Basis.IDENTITY, Vector3(x, 0, 18.6)))
	# Retro art panels on the side walls, each washed by a small spot.
	for side in [-1.0, 1.0]:
		for z in [13.0, 19.0]:
			var art: Node3D = _node(props, Node3D, "WallArt_%s_%d" % ["L" if side < 0 else "R", int(z)],
				Transform3D(Basis(Vector3.UP, -side * PI * 0.5), Vector3(side * (ROOM_HALF_WIDTH - 0.04), 2.2, z)))
			_box(art, "Frame", Vector3(0, 0, -0.01), Vector3(2.08, 1.08, 0.03), "dark_plastic")
			var canvas := QuadMesh.new()
			canvas.size = Vector2(2.0, 1.0)
			canvas.material = materials["masking_panel"]
			_mesh(art, "Canvas", canvas, Transform3D(Basis.IDENTITY, Vector3(0, 0, 0.007)))
			_spot(art, "Spot", Vector3(0, 1.5, 1.2), Vector3(0, 0, 0), Color(1.0, 0.85, 0.7), 2.5, 4.0, 40.0)


func _x_label(x: float) -> String:
	return str(int(round(x * 100))).replace("-", "m")


func _build_room_lights(root: Node3D) -> void:
	var lights: Node3D = _node(root, Node3D, "Lights")
	var disc := CylinderMesh.new()
	disc.top_radius = 0.11
	disc.bottom_radius = 0.11
	disc.height = 0.02
	disc.material = materials["light_panel"]
	var warm := Color(1.0, 0.87, 0.72)
	# Warm downlights over the approach and the seating area.
	for lane_index in LANE_INDICES:
		var x: float = lane_index * LANE_PITCH
		for z in [12.4, 14.6]:
			var name := "Approach_%s_%d" % [str(lane_index).replace("-", "m"), int(z * 10)]
			_mesh(lights, name + "_Fixture", disc, Transform3D(Basis.IDENTITY, Vector3(x, CEILING_Y - 0.01, z)))
			_spot(lights, name, Vector3(x, CEILING_Y - 0.05, z), Vector3(x, 0, z + 0.3), warm, 2.2, 7.0, 42.0, lane_index == 0)
	for x in [-2.85, 0.95, 3.8]:
		for z in [17.6, 20.2]:
			var name := "Settee_%d_%d" % [int(x * 100), int(z * 10)]
			_mesh(lights, name + "_Fixture", disc, Transform3D(Basis.IDENTITY, Vector3(x, CEILING_Y - 0.01, z)))
			_spot(lights, name, Vector3(x, CEILING_Y - 0.05, z), Vector3(x, 0, z), warm, 2.0, 7.0, 50.0)


func _build_inspection_cameras(root: Node3D) -> void:
	var cameras: Node3D = _node(root, Node3D, "InspectionCameras")
	var shots := {
		"Establishing": [Vector3(3.4, 3.7, 21.6), Vector3(-0.9, 0.4, 5.0), 62.0],
		"BowlerEye": [Vector3(1.0, 1.9, 13.6), Vector3(0, 0.25, -9.4), 45.0],
		"FoulLineLow": [Vector3(-0.3, 0.2, 10.7), Vector3(0.05, 0.08, -4.0), 55.0],
		"Arrows": [Vector3(0.35, 1.0, 7.6), Vector3(0.0, 0.0, 5.2), 55.0],
		"GutterDetail": [Vector3(1.3, 0.45, 7.2), Vector3(0.55, -0.05, 4.4), 55.0],
		"PinDeck": [Vector3(0.6, 0.5, -7.3), Vector3(-0.05, 0.22, -9.45), 50.0],
		"Masking": [Vector3(-1.6, 1.25, -3.6), Vector3(0.0, 1.0, -8.5), 55.0],
		"Reverse": [Vector3(-0.4, 1.7, -7.4), Vector3(0.4, 1.2, 16.0), 60.0],
		"BallReturn": [Vector3(2.3, 1.35, 17.8), Vector3(0.95, 0.4, 16.0), 50.0],
		"BallRack": [Vector3(1.5, 0.78, 16.95), Vector3(0.95, 0.42, 16.15), 40.0],
		"Seating": [Vector3(-4.2, 2.0, 13.2), Vector3(0.5, 0.6, 19.0), 60.0],
	}
	for shot_name in shots:
		var shot: Array = shots[shot_name]
		var camera: Camera3D = _node(cameras, Camera3D, shot_name, _look(shot[0], shot[1]))
		camera.fov = shot[2]
