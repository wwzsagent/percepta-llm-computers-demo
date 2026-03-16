"""Toy in-model execution trace generator.

Assumption(待验证): Percepta executes WebAssembly-like bytecode in transformer weights.
Here we reproduce the *behavioral shape* with a tiny stack VM and explicit trace tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


Arg = int | str | None
Instruction = Tuple[str, Arg]


@dataclass
class Frame:
    return_pc: int
    locals_: List[int] = field(default_factory=list)


@dataclass
class TraceVM:
    stack: List[int] = field(default_factory=list)
    trace: List[str] = field(default_factory=list)
    outputs: List[int] = field(default_factory=list)
    call_stack: List[Frame] = field(default_factory=list)

    # Backward-compatible debug mirror for existing code paths.
    locals_: List[int] = field(default_factory=list)

    def _emit_commit(self, delta: int) -> None:
        self.trace.append(f"commit({delta:+d},sts={len(self.stack)},bt=0)")

    def _u32(self, v: int) -> int:
        return int(v) & 0xFFFFFFFF

    def _ensure_local(self, frame: Frame, slot: int) -> None:
        if slot < 0:
            raise ValueError(f"local slot must be >=0, got {slot}")
        while len(frame.locals_) <= slot:
            frame.locals_.append(0)

    def _cur_frame(self) -> Frame:
        if not self.call_stack:
            raise RuntimeError("empty call stack")
        return self.call_stack[-1]

    def _build_labels(self, program: List[Instruction]) -> Dict[str, int]:
        labels: Dict[str, int] = {}
        for pc, (op, arg) in enumerate(program):
            if op == "label":
                if not isinstance(arg, str):
                    raise ValueError("label requires string name")
                labels[arg] = pc
        return labels

    def run(self, program: List[Instruction]) -> List[str]:
        self.stack.clear()
        self.trace.clear()
        self.outputs.clear()
        self.call_stack.clear()

        labels = self._build_labels(program)
        # Root frame returns to end-of-program sentinel.
        self.call_stack.append(Frame(return_pc=len(program)))
        pc = 0

        while pc < len(program):
            self.locals_ = list(self._cur_frame().locals_)
            op, arg = program[pc]

            if op == "i32.const":
                if arg is None:
                    raise ValueError("i32.const requires integer argument")
                val = self._u32(int(arg))
                self.stack.append(val)
                self.trace.append(f"{val:08x}")
                self._emit_commit(+1)
                pc += 1

            elif op == "i32.add":
                b = self.stack.pop()
                a = self.stack.pop()
                res = self._u32(a + b)
                self.stack.append(res)
                self.trace.append(f"{res:08x}")
                self._emit_commit(-1)
                pc += 1

            elif op == "i32.sub":
                b = self.stack.pop()
                a = self.stack.pop()
                res = self._u32(a - b)
                self.stack.append(res)
                self.trace.append(f"{res:08x}")
                self._emit_commit(-1)
                pc += 1

            elif op == "local.set":
                slot = int(arg) if arg is not None else None
                if slot is None:
                    raise ValueError("local.set requires integer slot")
                fr = self._cur_frame()
                self._ensure_local(fr, slot)
                fr.locals_[slot] = self.stack.pop()
                self.trace.append(f"local[{slot}]={fr.locals_[slot]:08x}")
                self._emit_commit(-1)
                pc += 1

            elif op == "local.get":
                slot = int(arg) if arg is not None else None
                if slot is None:
                    raise ValueError("local.get requires integer slot")
                fr = self._cur_frame()
                self._ensure_local(fr, slot)
                val = fr.locals_[slot]
                self.stack.append(val)
                self.trace.append(f"local[{slot}]=>{val:08x}")
                self._emit_commit(+1)
                pc += 1

            elif op == "label":
                self.trace.append(f"label({str(arg)})")
                pc += 1

            elif op == "jump":
                if not isinstance(arg, str):
                    raise ValueError("jump requires string label")
                if arg not in labels:
                    raise ValueError(f"unknown label: {arg}")
                self.trace.append(f"jmp({arg})")
                pc = labels[arg] + 1

            elif op == "jump_if_zero":
                if not isinstance(arg, str):
                    raise ValueError("jump_if_zero requires string label")
                if arg not in labels:
                    raise ValueError(f"unknown label: {arg}")
                cond = self.stack.pop()
                self._emit_commit(-1)
                if cond == 0:
                    self.trace.append(f"jz({arg})=taken")
                    pc = labels[arg] + 1
                else:
                    self.trace.append(f"jz({arg})=skip")
                    pc += 1

            elif op == "call":
                if not isinstance(arg, str):
                    raise ValueError("call requires string label")
                if arg not in labels:
                    raise ValueError(f"unknown label: {arg}")
                self.call_stack.append(Frame(return_pc=pc + 1))
                self.trace.append(f"call({arg})")
                pc = labels[arg] + 1

            elif op == "ret":
                if len(self.call_stack) <= 1:
                    raise ValueError("ret underflow: cannot return from root frame")
                fr = self.call_stack.pop()
                self.trace.append("ret")
                pc = fr.return_pc

            elif op == "output":
                val = self.stack[-1]
                self.outputs.append(val)
                self.trace.append(f"out({val:08x})")
                pc += 1

            elif op == "halt":
                self.trace.append("halt")
                break

            else:
                raise ValueError(f"Unknown opcode: {op}")

        return list(self.trace)


def demo_addition_program(a: int, b: int) -> List[Instruction]:
    return [
        ("i32.const", a),
        ("i32.const", b),
        ("i32.add", None),
        ("output", None),
        ("halt", None),
    ]


def demo_sum_to_n_program(n: int) -> List[Instruction]:
    """Program that computes 1+2+...+n using loop and locals.

    local[0] = i (countdown)
    local[1] = sum
    """

    return [
        ("i32.const", n),
        ("local.set", 0),
        ("i32.const", 0),
        ("local.set", 1),
        ("label", "loop"),
        ("local.get", 0),
        ("jump_if_zero", "end"),
        ("local.get", 1),
        ("local.get", 0),
        ("i32.add", None),
        ("local.set", 1),
        ("local.get", 0),
        ("i32.const", 1),
        ("i32.sub", None),
        ("local.set", 0),
        ("jump", "loop"),
        ("label", "end"),
        ("local.get", 1),
        ("output", None),
        ("halt", None),
    ]


def demo_call_program(n: int) -> List[Instruction]:
    """Function-style demo with nested calls.

    main: push n -> call add_two -> out -> halt
    add_two(x): return add_one(add_one(x))
    add_one(y): return y + 1

    Assumption(待验证): this stack-frame behavior approximates call/ret semantics
    from Percepta's internal VM.
    """

    return [
        ("i32.const", n),
        ("call", "add_two"),
        ("output", None),
        ("halt", None),
        ("label", "add_two"),
        ("local.set", 0),
        ("local.get", 0),
        ("call", "add_one"),
        ("call", "add_one"),
        ("ret", None),
        ("label", "add_one"),
        ("local.set", 0),
        ("local.get", 0),
        ("i32.const", 1),
        ("i32.add", None),
        ("ret", None),
    ]
