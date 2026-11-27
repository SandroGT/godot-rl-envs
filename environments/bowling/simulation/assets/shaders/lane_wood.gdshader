shader_type spatial;
render_mode diffuse_burley, specular_schlick_ggx;

// Lane and approach boards. The wood texture covers one lane width and tiles along V.
// Lanes carry an oil pattern: glossy from the foul line, drying out towards the pin deck.

uniform sampler2D wood_albedo : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec4 tint : source_color = vec4(1.0);
uniform vec2 uv_scale = vec2(1.0, 0.1);
uniform float oiled_roughness : hint_range(0.0, 1.0) = 0.05;
uniform float dry_roughness : hint_range(0.0, 1.0) = 0.3;
// Object-space Z where the oil starts drying out, and over how many metres.
uniform float oil_end_z = -1.5;
uniform float oil_fade = 3.0;
// 0 disables the oil pattern (approach), 1 is a full house shot.
uniform float oil_amount : hint_range(0.0, 1.0) = 1.0;

varying float lane_z;

void vertex() {
	lane_z = VERTEX.z;
}

void fragment() {
	vec3 wood = texture(wood_albedo, UV * uv_scale).rgb * tint.rgb;
	float oil = smoothstep(oil_end_z - oil_fade, oil_end_z + oil_fade, lane_z) * oil_amount;
	// House shot: heavier in the middle boards, lighter near the gutters.
	float across = abs(UV.x - 0.5) * 2.0;
	oil *= mix(1.0, 0.55, smoothstep(0.55, 1.0, across));
	ALBEDO = wood * mix(1.0, 0.9, oil);
	ROUGHNESS = mix(dry_roughness, oiled_roughness, oil);
	SPECULAR = 0.5;
	CLEARCOAT = mix(0.25, 1.0, oil);
	CLEARCOAT_ROUGHNESS = mix(0.25, 0.03, oil);
}
