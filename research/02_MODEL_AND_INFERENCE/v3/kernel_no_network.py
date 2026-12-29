"""Fail-closed kernel seccomp, applied ONLY inside the inference child before TF."""
import ctypes
import ctypes.util
import errno


def install():
    library = ctypes.util.find_library('seccomp')
    if library is None:
        raise RuntimeError('libseccomp missing: no network-isolated inference allowed')
    lib = ctypes.CDLL(library, use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    context = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError('seccomp initialization failed')
    try:
        for name in ('socket','socketpair','connect','bind','listen','accept','accept4',
                     'sendto','sendmsg','sendmmsg','recvfrom','recvmsg','recvmmsg'):
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and lib.seccomp_rule_add(context, 0x50000 | errno.EPERM, number, 0) != 0:
                raise RuntimeError('Cannot deny inference network syscall')
        if lib.seccomp_load(context) != 0:
            raise RuntimeError('Cannot load inference network filter')
    finally:
        lib.seccomp_release(context)
