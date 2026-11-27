extends SceneTree


func _initialize() -> void:
	call_deferred("_run")


func _run() -> void:
	var scene = load("res://scenes/main.tscn").instantiate()
	root.add_child(scene)
	current_scene = scene
	scene._rl_reset(42)
	var foot = scene.articulated_bowler.get_body("LowerLegL")
	assert(foot.global_position.z > scene.FOUL_LINE_Z)
	foot.global_position.z = scene.FOUL_LINE_Z - 0.1
	scene._check_foul_line()
	var result = scene._rl_observe()
	assert(result.terminated and not result.truncated)
	assert(result.info.is_foul and result.info.foul_reason == "foul_line")
	assert(result.reward == 0.0)
	scene._rl_reset(43)
	assert(not scene.foul)
	# The rule remains active after release, throughout the roll.
	scene._on_character_release_requested()
	foot = scene.articulated_bowler.get_body("LowerLegR")
	foot.global_position.z = scene.FOUL_LINE_Z - 0.1
	scene._check_foul_line()
	assert(scene.foul and scene.settled)
	print("FOUL_TEST_PASSED")
	quit(0)
