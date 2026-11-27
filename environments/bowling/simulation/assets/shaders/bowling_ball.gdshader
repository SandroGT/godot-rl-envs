shader_type spatial;
render_mode diffuse_burley, specular_schlick_ggx;

// Polished reactive-resin ball with a marbled swirl evaluated in object space,
// so the pattern rolls with the ball. Vertex color red marks the drilled holes.

uniform vec4 base_color : source_color = vec4(0.03, 0.03, 0.22, 1.0);
uniform vec4 swirl_color : source_color = vec4(0.35, 0.08, 0.62, 1.0);
uniform vec4 vein_color : source_color = vec4(0.85, 0.8, 1.0, 1.0);
uniform float swirl_scale = 2.4;
uniform float vein_strength : hint_range(0.0, 1.0) = 0.55;
uniform float pearl : hint_range(0.0, 1.0) = 0.35;
uniform float pattern_seed = 0.0;

varying vec3 object_direction;
varying float hole;

float hash(vec3 p) {
	p = fract(p * 0.3183099 + 0.1);
	p *= 17.0;
	return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float value_noise(vec3 x) {
	vec3 i = floor(x);
	vec3 f = fract(x);
	f = f * f * (3.0 - 2.0 * f);
	return mix(
		mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x),
			mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
		mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x),
			mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y),
		f.z);
}

float fbm(vec3 p) {
	float sum = 0.0;
	float amplitude = 0.5;
	for (int octave = 0; octave < 4; octave++) {
		sum += amplitude * value_noise(p);
		p = p * 2.03 + vec3(1.7, 9.2, 3.1);
		amplitude *= 0.5;
	}
	return sum;
}

void vertex() {
	object_direction = normalize(VERTEX);
	hole = COLOR.r;
}

void fragment() {
	vec3 p = object_direction * swirl_scale + vec3(pattern_seed);
	// Domain warping gives the flowing, folded look of a marbled coverstock.
	vec3 warp = vec3(fbm(p), fbm(p + vec3(5.2, 1.3, 2.8)), fbm(p + vec3(2.1, 7.7, 4.4)));
	float marble = fbm(p + 2.6 * warp);
	float veins = smoothstep(0.485, 0.5, marble) * (1.0 - smoothstep(0.5, 0.52, marble));
	vec3 color = mix(base_color.rgb, swirl_color.rgb, smoothstep(0.38, 0.62, marble));
	color = mix(color, vein_color.rgb, veins * vein_strength);
	// Pearl additive: a faint fresnel sheen tinted by the swirl colour.
	float facing = 1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0);
	color += swirl_color.rgb * pow(facing, 3.0) * pearl;

	ALBEDO = mix(color, vec3(0.008), hole);
	ROUGHNESS = mix(0.12, 0.7, hole);
	SPECULAR = 0.6;
	CLEARCOAT = 1.0 - hole;
	CLEARCOAT_ROUGHNESS = 0.02;
}
