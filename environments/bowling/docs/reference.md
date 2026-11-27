# Bowling reference

Details behind the [environment's page](../README.md).

## World

Distances are in metres. X runs across the lane, Y points up, and the ball travels toward
negative Z.

| Thing | Where |
|---|---|
| Foul line | Z = 10 |
| Lane | 1.05 wide (X from -0.525 to 0.525), from Z = 10 down to the pin deck |
| Head pin | X = 0, Z = -9 |
| Approach | Behind the foul line, Z above 10 |
| Bowler at reset | X drawn from -0.25 to 0.25; start line Z drawn from 10.8 to 13.5, with the pelvis 0.45 behind it |
| Ball | Radius 0.108, 6.5 kg |
| Pins | 1.5 kg each |

The physics engine is Jolt, at 60 ticks per second. One decision lasts two ticks, 1/30 of a
second. The release decision is answered only when the throw is over, so the whole roll is one
step.

One environment runs about 370 decisions per second on a desktop CPU (an AMD Ryzen 7 9800X3D),
about 12 times faster than real time. Training is slower than that, because the agent's own
updates take time too.

## Joints

Target angles are in degrees; an action value of -1 asks for the lower limit, +1 for the upper
limit and 0 for 0 degrees (each side of zero is scaled separately). The torque is the most
the joint's motor can apply. The motors turn at no more than 12 rad/s.

| # | Joint | X range | Y range | Z range | Torque (N m) |
|---|---|---|---|---|---|
| 1 | Spine | -30 to 30 | -25 to 25 | -25 to 25 | 200 |
| 2 | Neck | -25 to 25 | -40 to 40 | -20 to 20 | 50 |
| 3, 4 | Shoulders | -100 to 100 | -80 to 80 | -100 to 100 | 100 |
| 5, 6 | Elbows | | | 0 to 140 | 70 |
| 7, 8 | Wrists | -45 to 45 | | -45 to 45 | 20 |
| 9, 10 | Hips | -100 to 45 | -30 to 30 | -35 to 35 | 250 |
| 11, 12 | Knees | -5 to 135 | | | 250 |

An empty cell is an axis the joint does not have. For the elbows, any negative action value
asks for a straight arm.

**Order of the 26 motor targets in an action**, followed by the release as the 27th value:
spine X, Y, Z; neck X, Y, Z; left shoulder X, Y, Z; right shoulder X, Y, Z; left elbow Z; right
elbow Z; left wrist X, Z; right wrist X, Z; left hip X, Y, Z; right hip X, Y, Z; left knee X;
right knee X. `env.description["action_space"]["names"]` lists them.

**How a target is followed.** At every physics tick each joint's motor is asked for a speed
proportional to the angle still to cover (a critically damped response at 18 rad/s), capped at
the motor's speed limit. The physics engine applies it with the joint's torque limit. A target
is an angle to reach, not a torque and not an angle increment: repeating the same value keeps
asking for the same pose.

## State layout

| Indices | Content |
|---|---|
| 0 to 116 | For each body part: position (3), linear velocity (3), angular velocity (3), in world coordinates |
| 117 to 152 | For each joint: its three relative angles |
| 153 to 161 | Ball position, linear velocity, angular velocity |
| 162 to 171 | One flag per pin: 1 standing, 0 down |
| 172 to 205 | Pelvis position (3), foul line Z (1), position of each pin (30) |
| 206 | Fraction of control time left |

Body parts in order: pelvis, torso, head, left and right upper arm, left and right forearm,
left and right hand, left and right thigh, left and right lower leg. Joints in the order of
the table above.

Indices 0 to 205 hold `tanh(value / 5)` of the measurement. The same measurements, unscaled and
named, are in `info`.

## `info`

Returned by `reset` and `step`. The policy does not see it.

| Key | Content |
|---|---|
| `phase` | `"control"` while the ball is held, `"terminal"` when the episode is over |
| `pins_down_this_throw`, `pins_down`, `pins_standing`, `is_strike` | The pin count, the numbers of the fallen pins, a flag per pin |
| `is_foul`, `foul_reason` | `"foul_line"`, `"release_timeout"` or `"fell"` |
| `is_gutter` | The released ball is beyond the lane's sides |
| `body` | For each named body part: `position`, `rotation` (quaternion), `linear_velocity`, `angular_velocity` |
| `ball` | `position`, `rotation`, `linear_velocity`, `angular_velocity`, `held` |
| `pins` | For each pin: `id`, `standing`, `position`, `rotation` |
| `release` | Once released: the ball's `position`, `linear_velocity` and `angular_velocity` at that moment |
| `ball_trajectory` | Samples of the roll every 0.05 s: `[z, x, velocity z, velocity x]` |
| `pin_down_events` | For each fallen pin: its number, the time and the ball's position and velocity |
| `character_position`, `foul_line_z` | The pelvis position and the foul line |
| `telemetry` | `decision_step`, `last_action`, `phase`, `ball_held`, `pins_down`, `release` |
| `events` | Every event of the episode so far (below) |
| `reward_terms` | The terms of this step's reward (`step` only) |
| `physics_timeout` | The roll reached its 8-second limit (`step` only) |
| `recording` | Id, status and path of a requested video (last step only) |

**Events** carry a `type`, the `decision_step`, the `roll_time`, the `phase` and a snapshot of
the body and the ball: `episode_started` (in the info of `reset`), `control_step` (every
decision while holding), `ball_released`, `post_release_body` (the body one second after the
release), `roll_ended` (with the reason: `settled`, `gutter` or `physics_timeout`) and
`episode_ended` (a foul, with its reason and the body part that crossed the line).

## How an episode ends

- **The roll settles**: ball and pins stay still for 0.75 s. Pins are then counted; a pin is
  down when it has tilted past 45 degrees, left the pin deck or fallen below it.
- **A gutter ball**: once the ball has dropped into the gutter before the pin deck with every
  pin standing, the throw scores zero and the roll is not simulated to its end.
- **The 8-second limit** on the roll. The pins knocked down by then count.
- **A foul**, at any moment, including during the roll.

`terminated` is true in all four cases and `truncated` is always false.

## Recording

Recording is provided by the shared bridge (see [how it works](../../../docs/how-it-works.md));
the cameras and the `director` layout are bowling's. Pass `options={"recording": {...}}` to
`reset`. Fields, all optional except `path`:

| Field | Default | Meaning |
|---|---|---|
| `path` | | Output file |
| `format` | from the path's extension | `"mp4"`, `"gif"`, or `"replay"` for the raw replay as JSON |
| `layout` | `"single"`, or `"grid"` with several cameras | See below |
| `camera` / `cameras` | `"overview"` | One or more of `overview`, `side`, `pins`, `bowler`, `follow` |
| `size` | `[1280, 720]` | Width and height |
| `fps` | 30 | 1 to 60 |
| `overlay` | `true` | Show decision number, last action and pins on the video |
| `caption` | `""` | Text drawn on the video |
| `initial_hold_seconds` | 2 | Pause on the first frame |
| `final_hold_seconds` | 0 | Pause on the last frame |

| Layout | Output |
|---|---|
| `single` | One camera |
| `director` | Automatic cuts: the bowler until just after the release, then the ball, then the pins |
| `grid` | Every camera in one picture |
| `picture_in_picture` | The second camera inset in the first |
| `separate` | One file per camera |

| Camera | View |
|---|---|
| `overview` | High, behind the bowler, the whole lane |
| `side` | Beside the approach, at the foul line |
| `pins` | Low, in front of the pin deck |
| `bowler` | Close on the bowler |
| `follow` | Chases the ball down the lane |

The last step's `info["recording"]` holds the job's id. `env.wait_for_recording(id)` waits for
the file, `env.recording_status(id)` checks without waiting, and `env.close()` waits for every
video still being made. MP4 and GIF need FFmpeg on `PATH`, and rendering needs a GPU.

## Known limits

- **Results depend on the platform.** On Windows a test repeats exactly; on Linux the same
  seeds give partly different throws, as described in the
  [checkpoints](../checkpoints/README.md).
- **A throw depends on the throws before it.** The same seed gives the same starting position,
  and the same sequence of throws in a fresh process gives the same results. A single throw
  played after a different history can end differently. The published scores are for the 100
  test throws played in order in a fresh environment.
- **A recorded gutter ball can score differently.** A recorded throw is always simulated to
  its end, so that the video is complete, and a ball rolling on in the gutter occasionally
  knocks a pin down that the unrecorded throw never reaches.
- **Rolls often end on the 8-second limit.** Fallen pins keep rocking slowly, so nearly half
  of the throws that reach the pins never count as settled.
- **Only the lower legs are checked at the foul line**, not the soles in front of them.
- **Simple collision shapes.** Pins are capsules, and the lane, gutters and walls are boxes.
- **No frames or games.** Every episode is a single throw at a full rack.
