"""pad_input / unpad_input names for `movieroll.utils.flash_attn_no_pad`; not used on the distilled path."""


def _unused(*_, **__):
    raise RuntimeError("flash_attn stand-in: padding helpers are not part of the reference run")


pad_input = _unused
unpad_input = _unused
