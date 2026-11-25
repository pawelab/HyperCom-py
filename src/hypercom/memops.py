"""Unaligned loads and stores into byte buffers, and non-temporal 64-byte line stores, for numba kernels

The big-grid kernel keeps keys in 6-byte slots and ranks in 4 bytes over them in one byte buffer, as the R package's pool6
(src/grid_place.h, src/f2.h get48 / put48). These intrinsics read and write such fields at any byte offset with one machine load or
store (x86 allows unaligned access; LLVM picks byte moves elsewhere). stream_line copies a 64-byte staging line to the buffer with
non-temporal stores (no read for ownership, not kept in cache) and store_fence orders them, as R's _mm_stream_si128 / _mm_sfence;
on a CPU without them LLVM lowers the stores to ordinary ones and the fence to a no-op.
"""
import platform

from llvmlite import ir
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic

X86 = platform.machine().lower() in ("amd64", "x86_64", "x86", "i686")
MASK48 = (1 << 48) - 1


def byte_pointer(context, builder, aryty, ary, off, bits):
    data = context.make_array(aryty)(context, builder, ary).data
    ptr = builder.gep(builder.bitcast(data, ir.IntType(8).as_pointer()), [off])
    return builder.bitcast(ptr, ir.IntType(bits).as_pointer())


def make_load(bits):
    @intrinsic
    def load(typingctx, buf, off):
        if not isinstance(buf, types.Array) or not isinstance(off, types.Integer):
            return None

        def codegen(context, builder, signature, args):
            ptr = byte_pointer(context, builder, signature.args[0], args[0], args[1], bits)
            v = builder.load(ptr, align=1)
            return builder.zext(v, ir.IntType(64)) if bits < 64 else v

        return types.uint64(buf, off), codegen

    return load


def make_store(bits):
    @intrinsic
    def store(typingctx, buf, off, value):
        if not isinstance(buf, types.Array) or not isinstance(off, types.Integer) or not isinstance(value, types.Integer):
            return None

        def codegen(context, builder, signature, args):
            ptr = byte_pointer(context, builder, signature.args[0], args[0], args[1], bits)
            v = context.cast(builder, args[2], signature.args[2], types.uint64)
            builder.store(builder.trunc(v, ir.IntType(bits)) if bits < 64 else v, ptr, align=1)
            return context.get_dummy_value()

        return types.none(buf, off, value), codegen

    return store


load_u64 = make_load(64)
load_u32 = make_load(32)
load_u16 = make_load(16)
store_u64 = make_store(64)
store_u32 = make_store(32)
store_u16 = make_store(16)


@intrinsic
def address(typingctx, buf):
    """The address of a buffer's first byte, as a uint64 (for finding its 64-byte lines)"""
    if not isinstance(buf, types.Array):
        return None

    def codegen(context, builder, signature, args):
        data = context.make_array(signature.args[0])(context, builder, args[0]).data
        return builder.ptrtoint(data, ir.IntType(64))

    return types.uint64(buf), codegen


@intrinsic
def stream_line(typingctx, dst, off, src, soff):
    """Copy the 64 bytes at src[soff] (16-byte aligned) to dst[off] (64-byte aligned) with non-temporal stores"""
    if not isinstance(dst, types.Array) or not isinstance(src, types.Array):
        return None

    def codegen(context, builder, signature, args):
        vec = ir.VectorType(ir.IntType(64), 2)
        d = byte_pointer(context, builder, signature.args[0], args[0], args[1], 8)
        s = byte_pointer(context, builder, signature.args[2], args[2], args[3], 8)
        dv = builder.bitcast(d, vec.as_pointer())
        sv = builder.bitcast(s, vec.as_pointer())
        nt = builder.module.add_metadata([ir.Constant(ir.IntType(32), 1)])
        for k in range(4):
            v = builder.load(builder.gep(sv, [ir.Constant(ir.IntType(64), k)]), align=16)
            st = builder.store(v, builder.gep(dv, [ir.Constant(ir.IntType(64), k)]), align=16)
            st.set_metadata("nontemporal", nt)
        return context.get_dummy_value()

    return types.none(dst, off, src, soff), codegen


@intrinsic
def store_fence(typingctx):
    """Order the non-temporal stores before what follows (sfence on x86)"""

    def codegen(context, builder, signature, args):
        if X86:
            fn = cgutils.get_or_insert_function(builder.module, ir.FunctionType(ir.VoidType(), []), "llvm.x86.sse.sfence")
            builder.call(fn, [])
        else:
            builder.fence("seq_cst")
        return context.get_dummy_value()

    return types.none(), codegen
