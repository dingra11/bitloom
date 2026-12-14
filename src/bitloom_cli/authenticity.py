"""Detached Ed25519 signatures for an exact release name and BLM1 index digest."""
from pathlib import Path
import re
from .delivery import check, sha

DOMAIN=b'bitloom/blm1/release/v1\0'


def message(release, pin):
    if not isinstance(release,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',release):
        raise ValueError('Provide an explicit ASCII release name up to 128 characters')
    return DOMAIN+release.encode('ascii')+b'\0'+bytes.fromhex(check(pin))


def sign_index(registry, release, pin, signer):
    """Use an owner-provided key object. Never write or log the private key."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    if not isinstance(signer,Ed25519PrivateKey):
        raise TypeError('Expected Ed25519 signer')
    payload=message(release,pin)
    with (Path(registry)/'versions'/pin).open('rb') as f:
        data=f.read((16<<20)+1)
    if len(data)>16<<20 or sha(data)!=pin:
        raise ValueError('Index exceeds limit or differs from the supplied digest')
    return signer.sign(payload)


def verify_release(release, pin, public_key, signature):
    """Call before constructing a Store or PackedSession, even when offline."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if not isinstance(public_key,bytes) or len(public_key)!=32 or not isinstance(signature,bytes) or len(signature)!=64:
        raise ValueError('Expected raw 32-byte public key and 64-byte signature')
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(signature,message(release,pin))
    except InvalidSignature as exc:
        raise ValueError('Release signature rejected') from exc
    return pin
