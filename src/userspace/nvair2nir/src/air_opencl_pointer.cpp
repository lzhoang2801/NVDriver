//
// air_opencl_pointer.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

#include <deque>

namespace nvair {

static constexpr OpenCLPointer kUnknownPointer {1u, 0u, true, false};

OpenCLPointer AirToNirConverter::opencl_pointer(uint32_t vid) const {
    if (opencl_pointers) {
        auto it = opencl_pointers->values.find(vid);
        if (it != opencl_pointers->values.end())
            return it->second;
    }
    return kUnknownPointer;
}

static bool is_opencl_pointer_consumer(std::string_view name) {
    return name.starts_with("air.vload") ||
           name.starts_with("air.vstore") ||
           name.starts_with("air.async_wg_") ||
           name == "air.wait_wg_events";
}

static const AirValue *direct_callee(const AirModule &mod, const AirFunction &fn, const AirInst &inst) {
    if (inst.op != InstOp::Call || inst.operands.empty())
        return nullptr;
    const auto *callee = get_value(mod, &fn, inst.operands.front());
    return callee && callee->kind == ValueKind::Function ? callee : nullptr;
}

bool AirToNirConverter::uses_opencl_pointers() const {
    std::vector<InlineTarget> pending {{&mod, &fn, opts}};
    std::unordered_set<const AirFunction *> seen {&fn};
    while (!pending.empty()) {
        const auto caller = pending.back();
        pending.pop_back();
        for (const auto &inst : caller.function->insts) {
            const auto *callee = direct_callee(*caller.module, *caller.function, inst);
            if (!callee)
                continue;
            if (is_opencl_pointer_consumer(callee->name))
                return true;
            const auto target = resolve_module_call(callee->name, caller);
            if (target.function && seen.insert(target.function).second)
                pending.push_back(target);
        }
    }
    return false;
}

struct OpenCLPointerFlow {
    // Key individual leaves by their AIR indices, including fields beyond the NIR flattening limit.
    using Path = std::vector<uint32_t>;
    using Leaf = std::pair<uint32_t, Path>;

    struct Node {
        OpenCLPointer fact;
        std::vector<Node *> users;
        uint32_t alignment = 16u;
        uint32_t displacement = 0;
        bool protect = false;

        bool receive(OpenCLPointer incoming) {
            incoming.alignment = std::min(incoming.alignment, alignment);
            incoming.offset = (incoming.offset + displacement) % incoming.alignment;
            incoming.write_protected |= protect;
            return fact.merge(incoming);
        }
    };

    struct Frame {
        AirToNirConverter &air;
        Frame *parent;
        const AirInst *call;
        std::map<Leaf, Node> nodes;
        std::unordered_map<const AirInst *, Frame *> callees;

        uint32_t argument(uint32_t index) const {
            return call && index && index < call->operands.size() ? call->operands[index] : kInvalidId;
        }
    };

    std::deque<AirToNirConverter> helpers;
    std::deque<Frame> frames;
    std::vector<std::pair<Frame *, std::map<Leaf, Node>::iterator>> pending;

    Node &request(Frame &frame, uint32_t id, const Path &path) {
        auto [it, fresh] = frame.nodes.try_emplace(Leaf {id, path});
        if (fresh)
            pending.emplace_back(&frame, it);
        return it->second;
    }

    void scan(Frame &frame) {
        auto &air = frame.air;
        for (const auto &inst : air.fn.insts) {
            const auto *callee = direct_callee(air.mod, air.fn, inst);
            if (!callee)
                continue;
            const auto target = air.resolve_module_call(callee->name);
            if (!target.function) {
                if (!is_opencl_pointer_consumer(callee->name))
                    continue;
                for (size_t i = 1; i < inst.operands.size(); ++i) {
                    const auto id = inst.operands[i];
                    const auto *v = get_value(air.mod, &air.fn, id);
                    if (!v || v->type_id >= air.mod.types.size())
                        continue;
                    const auto kind = air.mod.types[v->type_id].kind;
                    if (kind == TypeKind::Pointer || kind == TypeKind::OpaquePointer)
                        request(frame, id, {});
                }
                continue;
            }
            bool recursive = false;
            for (auto *f = &frame; f; f = f->parent)
                recursive |= &f->air.fn == target.function;
            if (recursive)
                continue;

            auto &sub = helpers.emplace_back(*target.module,
                                             air.ep,
                                             *target.function,
                                             target.options,
                                             air.nir,
                                             air.b.impl,
                                             air.refl,
                                             air.err,
                                             air.target_sm);
            sub.is_inlined = true;
            sub.inline_depth = air.inline_depth + 1u;
            sub.linked_units = air.linked_units;
            sub.opencl_pointers = &air.opencl_pointers->calls[&inst];
            sub.find_escaped_allocas(true);
            sub.initialize_pointer_provenance();
            auto &child = frames.emplace_back(Frame {sub, &frame, &inst, {}, {}});
            frame.callees.emplace(&inst, &child);
            scan(child);
        }
    }

    static OpenCLPointer origin(const AirToNirConverter &air, uint32_t id, const AirType &type, bool protect) {
        auto alignment = air.get_ptr_max_align(id);
        if (const auto known = air.get_known_ptr_align(id))
            alignment = std::min(alignment, known);
        auto element = type.elem_type;
        if (element < air.mod.types.size() && air.mod.types[element].kind == TypeKind::Array)
            element = air.mod.types[element].elem_type;
        const bool events =
            type.kind == TypeKind::Pointer && type.addrspace == kAddrSpacePrivate && air.opencl_event_type(element);
        return {alignment, 0u, protect, events};
    }

    // A dynamic byte displacement may weaken alignment, but must not hide a second address origin.
    static bool integer_displacement(const Frame &frame, uint32_t id) {
        const auto &air = frame.air;
        std::vector<uint32_t> inputs {id};
        std::unordered_set<uint32_t> seen;
        while (!inputs.empty()) {
            const auto input = inputs.back();
            inputs.pop_back();
            if (!seen.insert(input).second)
                continue;
            const auto *v = get_value(air.mod, &air.fn, input);
            if (!v || v->type_id >= air.mod.types.size() || air.mod.types[v->type_id].kind != TypeKind::Integer)
                return false;
            if (v->kind == ValueKind::ConstInt || v->kind == ValueKind::ConstNull)
                continue;
            if (v->kind == ValueKind::Argument) {
                if (frame.parent && !integer_displacement(*frame.parent, frame.argument(v->arg_index + 1u)))
                    return false;
                continue;
            }
            auto def = air.def_inst_map.find(input);
            if (def == air.def_inst_map.end())
                return false;
            const auto &inst = *def->second;
            auto first = inst.operands.begin();
            if (inst.op == InstOp::Call && first != inst.operands.end()) {
                const auto *fn = get_value(air.mod, &air.fn, *first++);
                if (!fn ||
                    fn->kind != ValueKind::Function ||
                    !fn->name.starts_with("air.") ||
                    air.resolve_module_call(fn->name).function)
                    return false;
            } else if (inst.op != InstOp::Cast &&
                       inst.op != InstOp::BinOp &&
                       inst.op != InstOp::Freeze &&
                       inst.op != InstOp::Select &&
                       inst.op != InstOp::Phi) {
                return false;
            }
            inputs.insert(inputs.end(), first, inst.operands.end());
        }
        return true;
    }

    void connect(Frame &frame, const Leaf &leaf, Node &node) {
        auto &air = frame.air;
        const auto &[id, path] = leaf;
        const auto *v = get_value(air.mod, &air.fn, id);
        if (!v || v->type_id >= air.mod.types.size() || path.size() > kMaxAggregateDepth)
            return;
        const auto &type = air.mod.types[v->type_id];
        node.protect = type.addrspace == kAddrSpaceConstant ||
                       air.get_ptr_space(id) == kAddrSpaceConstant ||
                       v->is_constant_global;
        if (v->kind == ValueKind::Argument) {
            const auto index = v->arg_index + 1u;
            const auto param = air.mod.get_param_attr(air.fn.param_attr_id, index);
            node.protect |= param.is_readonly || param.is_readnone;
            if (frame.parent) {
                const auto source = frame.argument(index);
                if (source == kInvalidId)
                    return;
                const auto site = frame.parent->air.mod.get_param_attr(frame.call->param_attr_id, index);
                node.protect |= site.is_readonly || site.is_readnone;
                request(*frame.parent, source, path).users.push_back(&node);
                return;
            }
            for (const auto &arg : air.ep.args)
                if (arg.arg_index == v->arg_index && arg.declared_read)
                    node.protect = true;
        }

        auto link = [&](uint32_t source, const Path &field) { request(frame, source, field).users.push_back(&node); };
        if (v->kind == ValueKind::ConstExpr) {
            uint32_t base;
            uint64_t offset;
            if (v->expr_op == ConstCast && v->expr_operands.size() >= 3) {
                link(v->expr_operands[2], path);
            } else if (decode_const_gep(air.mod, air.fn, *v, base, offset)) {
                node.displacement = static_cast<uint32_t>(offset);
                link(base, path);
            }
            return;
        }

        const auto def = air.def_inst_map.find(id);
        if (v->kind == ValueKind::Argument ||
            v->kind == ValueKind::GlobalVar ||
            (def != air.def_inst_map.end() && def->second->op == InstOp::Alloca)) {
            if (path.empty() && (type.kind == TypeKind::Pointer || type.kind == TypeKind::OpaquePointer))
                node.fact = origin(air, id, type, node.protect);
            return;
        }
        if (def == air.def_inst_map.end() || def->second->operands.empty())
            return;
        const auto &inst = *def->second;
        const auto &args = inst.operands;
        switch (inst.op) {
        case InstOp::Gep:
            node.alignment = air.gep_offset_alignment(inst, &node.displacement);
            link(args.front(), path);
            break;
        case InstOp::Cast:
        case InstOp::Freeze:
            link(args.front(), path);
            break;
        case InstOp::BinOp: {
            const auto op = static_cast<BinOpKind>(inst.subop);
            if (args.size() != 2 || (op != BinOpKind::Add && op != BinOpKind::Sub))
                break;
            for (size_t i = 0; i < (op == BinOpKind::Add ? 2u : 1u); ++i) {
                const auto offset = args[1 - i];
                const auto *delta = get_value(air.mod, &air.fn, offset);
                if (delta && (delta->kind == ValueKind::ConstInt || delta->kind == ValueKind::ConstNull))
                    node.displacement = static_cast<uint32_t>(op == BinOpKind::Add ? delta->int_val : -delta->int_val);
                else if (integer_displacement(frame, offset))
                    node.alignment = air.compute_int_align(offset);
                else
                    continue;
                link(args[i], path);
                break;
            }
            break;
        }
        case InstOp::Select:
        case InstOp::Phi:
            for (size_t i = inst.op == InstOp::Select; i < args.size(); ++i)
                link(args[i], path);
            break;
        case InstOp::Load:
            if (auto source = air.pointer_reload_sources.find(id); source != air.pointer_reload_sources.end())
                link(source->second, path);
            break;
        case InstOp::ExtractVal: {
            Path field = inst.indices;
            field.insert(field.end(), path.begin(), path.end());
            link(args.front(), field);
            break;
        }
        case InstOp::InsertVal:
            if (args.size() != 2)
                break;
            if (path.size() >= inst.indices.size() &&
                std::equal(inst.indices.begin(), inst.indices.end(), path.begin()))
                link(args[1], Path(path.begin() + inst.indices.size(), path.end()));
            else
                link(args.front(), path);
            break;
        case InstOp::Call:
            if (auto it = frame.callees.find(&inst); it != frame.callees.end()) {
                auto &sub = *it->second;
                for (const auto &ret : sub.air.fn.insts)
                    if (ret.op == InstOp::Ret && !ret.operands.empty())
                        request(sub, ret.operands.front(), path).users.push_back(&node);
            }
            break;
        default:
            break;
        }
    }

    static void propagate(std::vector<Node *> &work) {
        while (!work.empty()) {
            const auto *node = work.back();
            work.pop_back();
            for (auto *user : node->users)
                if (user->receive(node->fact))
                    work.push_back(user);
        }
    }
};

void AirToNirConverter::propagate_opencl_pointers() {
    OpenCLPointerFlow flow;
    flow.frames.push_back(OpenCLPointerFlow::Frame {*this, nullptr, nullptr, {}, {}});
    flow.scan(flow.frames.front());
    std::vector<OpenCLPointerFlow::Node *> work;
    while (!flow.pending.empty()) {
        auto [frame, it] = flow.pending.back();
        flow.pending.pop_back();
        flow.connect(*frame, it->first, it->second);
        if (it->second.fact.alignment)
            work.push_back(&it->second);
    }

    // First solve loops with known origins. Unresolved sources and cycles must then constrain all their users.
    flow.propagate(work);
    for (auto &frame : flow.frames) {
        for (auto &[leaf, node] : frame.nodes) {
            if (!node.fact.alignment) {
                node.fact = kUnknownPointer;
                work.push_back(&node);
            }
        }
    }
    flow.propagate(work);
    for (auto &frame : flow.frames)
        for (const auto &[leaf, node] : frame.nodes)
            if (leaf.second.empty())
                frame.air.opencl_pointers->values.emplace(leaf.first, node.fact);
}

}
