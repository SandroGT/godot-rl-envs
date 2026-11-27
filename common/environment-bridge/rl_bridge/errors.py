class RLBridgeError(RuntimeError):
    """Base class for bridge and remote-environment failures."""


class ProtocolError(RLBridgeError):
    """The peer sent an invalid or incompatible protocol message."""


class InvalidAction(RLBridgeError):
    """The action has the wrong type, shape, range, or is currently masked."""


class EpisodeFinished(RLBridgeError):
    """step() was called after termination or truncation."""


class NotReset(RLBridgeError):
    """step() was called before reset()."""


ERROR_TYPES = {
    "invalid_action": InvalidAction,
    "episode_finished": EpisodeFinished,
    "not_reset": NotReset,
    "bad_request": ProtocolError,
}
