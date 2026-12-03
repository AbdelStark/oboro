"""Private ctypes declarations for the v1 host ABI."""

import ctypes as C
import sys


class Report(C.Structure):
    _fields_ = [
        ("pq_qrom_bits", C.c_double),
        ("verified_queries", C.c_uint64),
        ("proof_bytes", C.c_uint64),
    ]


def load(path):
    lib = C.CDLL(str(path))
    # char* arguments below borrow immutable binary bytes with explicit lengths.
    # No native call retains a pointer into Python-managed memory.
    u32, handle, size, data = C.c_uint32, C.c_uint64, C.c_size_t, C.c_char_p
    verify = [data, size, data, size, data, size, C.POINTER(Report)]
    for name, args in {
        "oboro_bridge_v1_session_new": [
            u32, C.POINTER(C.c_int8), size, C.POINTER(C.c_int16), size,
            data, size, C.POINTER(handle),
        ],
        "oboro_bridge_v1_push_layer_trace": [handle, data, size],
        "oboro_bridge_v1_prove_batch": [handle],
        "oboro_bridge_v1_copy_artifact": [handle, u32, C.POINTER(C.c_uint8), size, C.POINTER(size)],
        "oboro_bridge_v1_session_free": [handle],
        "oboro_verify_obp": verify,
        "oboro_verify_public_fixture_obp": verify,
    }.items():
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = C.c_int32
    return lib


def signed_array(source, ctype, length, shapes):
    """Check native signed dtype and logical shape before making an aligned host copy."""
    with memoryview(source) as view:
        fmt = view.format
        if fmt[:1] in ("@", "=", "<", ">", "!"):
            prefix, fmt = fmt[0], fmt[1:]
            if ((prefix == "<" and sys.byteorder != "little") or
                    (prefix in (">", "!") and sys.byteorder != "big")):
                raise TypeError("expected a native-endian signed integer host buffer")
        if fmt not in ("b", "h", "i", "l", "q") or view.itemsize != C.sizeof(ctype):
            raise TypeError("unexpected signed integer buffer dtype")
        if not view.c_contiguous or view.shape not in shapes:
            raise ValueError("unexpected buffer shape or strides")
        return (ctype * length).from_buffer_copy(view)
