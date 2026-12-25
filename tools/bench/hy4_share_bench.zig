//! A verify pass's routed experts over 41 layers, by how many picks a row shares with the row before (synthetic weights).
const std = @import("std");
const mtl = @import("metal");
const ex = @import("core/exl3_projection.zig");
const ours = @import("families/hy4_flash/metal_exl3_experts.zig");
pub const safetensors = @import("core/safetensors.zig");
pub const checkpoint_file_cache = @import("core/checkpoint_file_cache.zig");
pub const quant = @import("core/quant/quant.zig");
pub const exl3_load = @import("core/exl3_load.zig");
pub const exl3_layout = @import("core/exl3_layout.zig");
pub const exl3_format = @import("core/exl3_format.zig");
pub const exl3_fast_dispatch = @import("core/exl3_fast_dispatch.zig");
const opts = mtl.ResourceOptions.shared;
const width = 1536;
const experts = 512;
const picks = 16;
const layers = 41;
const Owner = struct {
    d: mtl.Device,
    pub fn alloc(self: Owner, n: usize) !mtl.Buffer {
        return self.d.buffer(n, opts);
    }
};
pub fn main() !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const d = try mtl.Device.init();
    const q = try d.queue();
    const k = try ours.Kernels.load(d);
    const stride = width * width / 2;
    const held = try d.buffer(3 * experts * stride, opts);
    var seed: u64 = 0x9e3779b97f4a7c15;
    for (held.slice(u64, held.length() / 8)) |*v| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        v.* = seed;
    }
    const scales = try d.buffer(width * 2, opts);
    for (scales.slice(f16, width)) |*v| v.* = 1.0;
    const gate_up = try d.buffer(2 * experts * @sizeOf(ex.ExpertDescriptor), opts);
    const down = try d.buffer(experts * @sizeOf(ex.ExpertDescriptor), opts);
    for (0..3) |side| for (0..experts) |i| {
        const m = try ex.descriptor(.{ .trellis = .{ .buffer = held, .offset = (side * experts + i) * stride }, .suh = .{ .buffer = scales }, .svh = .{ .buffer = scales }, .k = width, .n = width, .width = .{ .halves = if (side == 2 or i % 4 == 0) 8 else 6 }, .codebook = .mul1 });
        if (side < 2) gate_up.slice(ex.ExpertDescriptor, 2 * experts)[side * experts + i] = m else down.slice(ex.ExpertDescriptor, experts)[i] = m;
    };
    const most = 6;
    const x = try d.buffer(most * width * 2, opts);
    for (x.slice(u16, most * width), 0..) |*v, i| v.* = @intCast(0x3c00 + i % 64);
    const ids = try d.buffer(layers * most * picks * 4, opts);
    const act = try d.buffer(most * picks * width * 2, opts);
    const out = try d.buffer(most * picks * width * 4, opts);
    const s = try ours.Scratch.init(Owner{ .d = d }, most, picks, width, width);
    var prng = std.Random.DefaultPrng.init(41);
    const rng = prng.random();
    for ([_]bool{ false, true }) |shares| for ([_]u32{ 0, 4, 10 }) |tenths| {
        const w: ours.Weights = .{ .gate_up = gate_up, .down = down, .held = .{ held, scales }, .count = experts, .shares = shares };
        for ([_]u32{ 1, 2, 4, 6 }) |rows| {
            var times: [15]f64 = undefined;
            var unique: usize = 0;
            for (0..19) |rep| {
                unique = 0;
                for (0..layers) |l| {
                    const all = ids.slice(u32, ids.length() / 4)[l * most * picks ..][0 .. rows * picks];
                    var seen: [experts]bool = @splat(false);
                    for (0..rows) |r| {
                        var order: [experts]u32 = undefined;
                        for (&order, 0..) |*v, i| v.* = @intCast(i);
                        for (0..picks) |p| {
                            const again = r > 0 and rng.uintLessThan(u32, 10) < tenths;
                            const from = if (again) std.mem.findScalar(u32, order[p..], all[(r - 1) * picks + p]) else null;
                            std.mem.swap(u32, &order[p], &order[if (from) |f| p + f else rng.intRangeLessThan(usize, p, experts)]);
                            all[r * picks + p] = order[p];
                            unique += @intFromBool(!seen[order[p]]);
                            seen[order[p]] = true;
                        }
                    }
                }
                const inner = mtl.objc.Pool.push();
                defer inner.pop();
                const cb = q.commandBuffer();
                const e = cb.compute(.concurrent);
                for (0..layers) |l| try k.run(e, w, s, .{ .buffer = x }, .{ .buffer = ids, .offset = l * most * picks * 4 }, .{ .buffer = act }, .{ .buffer = out }, .{ .rows = rows, .picks = picks, .width = width, .inner = width, .limit = 10 });
                e.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.GpuFailure;
                if (rep >= 4) times[rep - 4] = cb.gpuSeconds() * 1e3;
            }
            std.mem.sort(f64, &times, {}, std.sort.asc(f64));
            std.debug.print("{s} {d} rows, {d:3}% different: {d:6.2} ms\n", .{ if (shares) "shared" else "apart ", rows, 100 * unique / (layers * rows * picks), times[7] });
        }
    };
}
