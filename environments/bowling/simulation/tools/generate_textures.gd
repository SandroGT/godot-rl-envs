extends SceneTree

## Bakes the procedural venue textures to PNG files (plus their import settings).
##
## Run headless from the simulation directory (tools/build_visuals.py does this):
##   godot --headless --path . --script res://tools/generate_textures.gd
## Output is deterministic: every generator draws from a fixed seed.

const OUTPUT_DIR := "res://assets/generated/textures/"
const LANE_BOARDS := 39


func _initialize() -> void:
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(OUTPUT_DIR))
	_save("lane_wood_albedo", _lane_wood(512, 2048), true)
	_save("carpet_albedo", _carpet(512), true)
	_save("masking_panel", _masking_panel(1024, 512), false)
	_save("scoreboard", _scoreboard(512, 288), false)
	quit(0)


func _save(texture_name: String, image: Image, repeat_3d: bool) -> void:
	var path := OUTPUT_DIR + texture_name + ".png"
	image.save_png(ProjectSettings.globalize_path(path))
	# VRAM-compressed with mipmaps: these textures are seen at grazing angles down a 20 m lane.
	var import_settings := ConfigFile.new()
	import_settings.set_value("remap", "importer", "texture")
	import_settings.set_value("remap", "type", "CompressedTexture2D")
	import_settings.set_value("params", "compress/mode", 2)
	import_settings.set_value("params", "compress/high_quality", not repeat_3d)
	import_settings.set_value("params", "mipmaps/generate", true)
	import_settings.set_value("params", "detect_3d/compress_to", 0)
	import_settings.save(ProjectSettings.globalize_path(path + ".import"))
	print("texture ", path)


## Maple lane boards running along V. The texture covers one lane width (39 boards)
## and tiles seamlessly along V, so the lane shader can repeat it down the lane.
func _lane_wood(width: int, height: int) -> Image:
	var image := Image.create(width, height, false, Image.FORMAT_RGB8)
	var rng := RandomNumberGenerator.new()
	rng.seed = 1960
	var grain := FastNoiseLite.new()
	grain.seed = 7
	grain.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	grain.frequency = 1.0
	var fiber := FastNoiseLite.new()
	fiber.seed = 11
	fiber.noise_type = FastNoiseLite.TYPE_VALUE_CUBIC
	fiber.frequency = 1.0

	var board_width := float(width) / LANE_BOARDS
	# Each board is made of a few lengths with their own tone, separated by butt joints.
	var joints: Array = []
	var tones: Array = []
	for board in LANE_BOARDS:
		var board_joints: Array[float] = []
		var joint_count := rng.randi_range(1, 2)
		var start := rng.randf()
		for joint in joint_count:
			board_joints.append(fmod(start + float(joint) / joint_count, 1.0))
		board_joints.sort()
		joints.append(board_joints)
		var piece_tones: Array[Color] = []
		for piece in joint_count:
			var warmth := rng.randf_range(-1.0, 1.0)
			var value := rng.randf_range(0.9, 1.06)
			piece_tones.append(Color(
				(0.83 + 0.03 * warmth) * value,
				(0.66 + 0.012 * warmth) * value,
				(0.47 - 0.03 * warmth) * value,
			))
		tones.append(piece_tones)

	for y in height:
		var v := float(y) / height
		var angle := TAU * v
		for x in width:
			var board := mini(int(x / board_width), LANE_BOARDS - 1)
			var local := (x - board * board_width) / board_width
			var board_joints: Array = joints[board]
			var piece := 0
			var joint_distance := 1.0
			for joint_index in board_joints.size():
				var joint_v: float = board_joints[joint_index]
				if v >= joint_v:
					piece = joint_index
				var dv := absf(v - joint_v)
				joint_distance = minf(joint_distance, minf(dv, 1.0 - dv))
			var piece_tones: Array = tones[board]
			var tone: Color = piece_tones[(piece + 1) % piece_tones.size()]
			# Long streaky grain: low frequency along the board, high across it.
			var gx := x * 0.11 + board * 13.7
			var streak := grain.get_noise_3d(gx, cos(angle) * 4.0, sin(angle) * 4.0)
			var lines := 0.5 + 0.5 * sin(streak * 9.0 + x * 0.55 + board * 2.1)
			var fine := fiber.get_noise_3d(x * 0.9 + board * 50.0, cos(angle) * 60.0, sin(angle) * 60.0)
			var shade := 1.0 - 0.10 * pow(lines, 3.0) + 0.035 * fine
			# Board seams and butt joints are thin darker lines.
			var seam := minf(local, 1.0 - local) * board_width
			if seam < 0.75:
				shade *= 0.72
			if joint_distance * height < 1.2:
				shade *= 0.68
			image.set_pixel(x, y, Color(tone.r * shade, tone.g * shade, tone.b * shade))
	return image


## Tileable "cosmic" bowling carpet: dark navy with neon confetti shapes.
func _carpet(size: int) -> Image:
	var image := Image.create(size, size, false, Image.FORMAT_RGB8)
	var rng := RandomNumberGenerator.new()
	rng.seed = 1977
	var noise := FastNoiseLite.new()
	noise.seed = 3
	noise.frequency = 1.0
	for y in size:
		for x in size:
			# Wrapped in X; the slow drift in Y is too faint to show a seam.
			var a := TAU * x / size
			var n := noise.get_noise_3d(cos(a) * 3.0, sin(a) * 3.0, float(y) * 0.04)
			var pile := rng.randf_range(-0.012, 0.012)
			image.set_pixel(x, y, Color(0.035 + pile + 0.01 * n, 0.04 + pile + 0.012 * n, 0.09 + pile + 0.02 * n))
	var palette := [
		Color(0.95, 0.18, 0.62), Color(0.1, 0.85, 0.95), Color(1.0, 0.82, 0.15),
		Color(1.0, 0.45, 0.1), Color(0.45, 0.95, 0.3), Color(0.55, 0.35, 1.0),
	]
	for shape in 170:
		var color: Color = palette[rng.randi() % palette.size()]
		var center := Vector2(rng.randf() * size, rng.randf() * size)
		var radius := rng.randf_range(4.0, 11.0)
		var kind := rng.randi() % 4
		var rotation := rng.randf() * TAU
		_draw_shape(image, kind, center, radius, rotation, color)
	return image


func _draw_shape(image: Image, kind: int, center: Vector2, radius: float, rotation: float, color: Color) -> void:
	var size := image.get_width()
	var extent := int(radius * 2.2) + 2
	for dy in range(-extent, extent + 1):
		for dx in range(-extent, extent + 1):
			var p := Vector2(dx, dy).rotated(-rotation)
			var coverage := 0.0
			match kind:
				0: # ring
					coverage = 1.0 - clampf(absf(p.length() - radius) - 1.0, 0.0, 1.0)
				1: # dot
					coverage = 1.0 - clampf(p.length() - radius * 0.45, 0.0, 1.0)
				2: # triangle outline
					var d := maxf(maxf(-p.y - radius * 0.5, p.y * 0.5 + absf(p.x) * 0.866 - radius * 0.5), 0.0)
					var inside := maxf(-p.y - radius * 0.5, p.y * 0.5 + absf(p.x) * 0.866 - radius * 0.5)
					coverage = 1.0 - clampf(absf(inside) - 0.9, 0.0, 1.0) if d >= 0.0 else 0.0
				3: # squiggle
					var wave := sin(p.x / radius * PI * 1.5) * radius * 0.35
					coverage = 1.0 - clampf(absf(p.y - wave) - 1.0, 0.0, 1.0) if absf(p.x) < radius * 1.6 else 0.0
			if coverage <= 0.0:
				continue
			var px := posmod(int(center.x) + dx, size)
			var py := posmod(int(center.y) + dy, size)
			image.set_pixel(px, py, image.get_pixel(px, py).lerp(color, coverage * 0.9))


## Artwork for the masking unit that hides each pinsetter: night gradient with retro swooshes.
func _masking_panel(width: int, height: int) -> Image:
	var image := Image.create(width, height, false, Image.FORMAT_RGB8)
	var rng := RandomNumberGenerator.new()
	rng.seed = 300
	var top := Color(0.025, 0.02, 0.09)
	var middle := Color(0.10, 0.035, 0.22)
	var bottom := Color(0.30, 0.04, 0.26)
	var bands := [
		[Color(1.0, 0.42, 0.08), 0.62, 0.035],
		[Color(1.0, 0.16, 0.45), 0.70, 0.025],
		[Color(0.08, 0.80, 0.95), 0.78, 0.018],
	]
	for y in height:
		var v := float(y) / height
		var base := top.lerp(middle, smoothstep(0.0, 0.55, v)).lerp(bottom, smoothstep(0.55, 1.0, v))
		for x in width:
			var u := float(x) / width
			var color := base
			for band in bands:
				# A gentle S-curve swoosh across the panel.
				var curve: float = band[1] + 0.10 * sin(u * PI * 1.4 - 0.6) - 0.12 * u
				var distance := absf(v - curve)
				var thickness: float = band[2]
				var line := 1.0 - smoothstep(thickness * 0.55, thickness, distance)
				var halo := (1.0 - smoothstep(0.0, thickness * 3.0, distance)) * 0.18
				color = color.lerp(band[0], clampf(line + halo, 0.0, 1.0))
			image.set_pixel(x, y, color)
	for star in 90:
		var p := Vector2i(rng.randi_range(2, width - 3), rng.randi_range(2, int(height * 0.55)))
		var brightness := rng.randf_range(0.35, 1.0)
		var star_color := Color(brightness, brightness, brightness * 0.95)
		image.set_pixelv(p, star_color)
		if brightness > 0.8:
			for offset in [Vector2i(1, 0), Vector2i(-1, 0), Vector2i(0, 1), Vector2i(0, -1)]:
				image.set_pixelv(p + offset, image.get_pixelv(p + offset).lerp(star_color, 0.5))
	return image


## A blank scoring screen: header bar and a 10-frame grid for two bowlers.
func _scoreboard(width: int, height: int) -> Image:
	var image := Image.create(width, height, false, Image.FORMAT_RGB8)
	var background := Color(0.02, 0.05, 0.14)
	image.fill(background)
	image.fill_rect(Rect2i(0, 0, width, 46), Color(0.07, 0.30, 0.65))
	image.fill_rect(Rect2i(0, 46, width, 3), Color(1.0, 0.55, 0.1))
	var grid := Color(0.55, 0.68, 0.9)
	var left := 16
	var right := width - 16
	var frame_width := float(right - left - 50) / 10.0
	for row in 2:
		var top := 78 + row * 92
		var bottom := top + 72
		image.fill_rect(Rect2i(left, top, right - left, bottom - top), Color(0.04, 0.09, 0.22))
		image.fill_rect(Rect2i(left, top, right - left, 2), grid)
		image.fill_rect(Rect2i(left, bottom, right - left, 2), grid)
		for frame in 11:
			var x := left + int(frame * frame_width)
			image.fill_rect(Rect2i(x, top, 2, bottom - top), grid)
			if frame < 10:
				image.fill_rect(Rect2i(x + int(frame_width * 0.55), top, 1, 26), grid)
				image.fill_rect(Rect2i(x + int(frame_width * 0.55), top + 26, int(frame_width * 0.45), 1), grid)
		image.fill_rect(Rect2i(right - 1, top, 2, bottom - top), grid)
	return image
