"""Exact truth-table front end used by the functional oracle.

Variable order is significant.  Row zero is the all-zero assignment and the
last listed variable is the least-significant bit of a row index.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence


class PlaError(ValueError):
    """Raised when a PLA is malformed or is not a completely specified function."""


def _logical_lines(text: str) -> Iterator[tuple[int, str]]:
    pending = ""
    start = 0
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if not pending:
            start = number
        pending = f"{pending} {line}".strip()
        if pending.endswith("\\"):
            pending = pending[:-1].rstrip()
            continue
        yield start, pending
        pending = ""
    if pending:
        yield start, pending


def assignment_bit(index: int, variable_count: int, position: int) -> int:
    return (index >> (variable_count - position - 1)) & 1


def project_index(index: int, variable_count: int, positions: Sequence[int]) -> int:
    result = 0
    for position in positions:
        result = (result << 1) | assignment_bit(index, variable_count, position)
    return result


def make_index(bits_by_position: Mapping[int, int], variable_count: int) -> int:
    result = 0
    for position in range(variable_count):
        result = (result << 1) | int(bits_by_position[position])
    return result


def reorder_values(
    values: Sequence[int], old_variables: Sequence[str], new_variables: Sequence[str]
) -> tuple[int, ...]:
    """Return the same function with a different variable ordering."""
    if set(old_variables) != set(new_variables) or len(old_variables) != len(new_variables):
        raise ValueError("variable orders must contain the same unique names")
    old_position = {name: pos for pos, name in enumerate(old_variables)}
    n = len(old_variables)
    result: list[int] = []
    for new_index in range(1 << n):
        old_index = 0
        for old_name in old_variables:
            new_pos = new_variables.index(old_name)
            old_index = (old_index << 1) | assignment_bit(new_index, n, new_pos)
        result.append(int(values[old_index]))
    return tuple(result)


@dataclass(frozen=True)
class BooleanFunction:
    variables: tuple[str, ...]
    values: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(set(self.variables)) != len(self.variables):
            raise ValueError("Boolean-function variable names must be unique")
        if len(self.values) != 1 << len(self.variables):
            raise ValueError("truth-table length must be exactly 2^variable_count")
        if any(value not in (0, 1) for value in self.values):
            raise ValueError("Boolean function must be completely specified with 0/1 values")

    @property
    def support_size(self) -> int:
        return len(self.variables)

    @property
    def canonical_id(self) -> str:
        payload = "\0".join(self.variables).encode("utf-8") + b"\0" + bytes(self.values)
        return sha256(payload).hexdigest()

    @property
    def short_id(self) -> str:
        return self.canonical_id[:16]

    def value_for(self, assignment: Mapping[str, int]) -> int:
        index = 0
        for variable in self.variables:
            index = (index << 1) | int(assignment[variable])
        return self.values[index]

    def essential_positions(self) -> tuple[int, ...]:
        n = len(self.variables)
        essential: list[int] = []
        for position in range(n):
            mask = 1 << (n - position - 1)
            if any(
                self.values[index] != self.values[index | mask]
                for index in range(1 << n)
                if not index & mask
            ):
                essential.append(position)
        return tuple(essential)

    def normalized(self) -> "BooleanFunction":
        positions = self.essential_positions()
        if len(positions) == len(self.variables):
            return self
        variables = tuple(self.variables[position] for position in positions)
        values: list[int] = []
        n = len(self.variables)
        for small_index in range(1 << len(positions)):
            bits = {position: 0 for position in range(n)}
            for offset, position in enumerate(positions):
                bits[position] = assignment_bit(small_index, len(positions), offset)
            values.append(self.values[make_index(bits, n)])
        return BooleanFunction(variables, tuple(values))

    def cofactor(self, fixed: Mapping[str, int]) -> "BooleanFunction":
        unknown = set(fixed).difference(self.variables)
        if unknown:
            raise ValueError(f"cofactor contains unknown variable(s): {sorted(unknown)}")
        remaining = tuple(name for name in self.variables if name not in fixed)
        values: list[int] = []
        for index in range(1 << len(remaining)):
            assignment = dict(fixed)
            assignment.update(
                (name, assignment_bit(index, len(remaining), position))
                for position, name in enumerate(remaining)
            )
            values.append(self.value_for(assignment))
        return BooleanFunction(remaining, tuple(values)).normalized()

    @classmethod
    def input(cls, name: str) -> "BooleanFunction":
        return cls((name,), (0, 1))

    @classmethod
    def constant(cls, value: int) -> "BooleanFunction":
        return cls((), (int(value),))


@dataclass(frozen=True)
class TruthTable:
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    rows: tuple[tuple[int, ...], ...]
    source: Path | None = None

    def __post_init__(self) -> None:
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError("input labels must be unique")
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError("output labels must be unique")
        overlap = set(self.inputs).intersection(self.outputs)
        if overlap:
            raise ValueError(
                f"input/output labels must be disjoint for network export: {sorted(overlap)}"
            )
        if len(self.rows) != 1 << len(self.inputs):
            raise ValueError("truth table must have exactly 2^N rows")
        if any(len(row) != len(self.outputs) for row in self.rows):
            raise ValueError("truth-table output width mismatch")

    def function(self, output_index: int) -> BooleanFunction:
        return BooleanFunction(
            self.inputs,
            tuple(row[output_index] for row in self.rows),
        ).normalized()


def _cube_matches(cube: str, bits: str) -> bool:
    return all(pattern == "-" or pattern == value for pattern, value in zip(cube, bits))


def read_pla(path: str | Path, *, max_inputs: int | None = 8) -> TruthTable:
    """Read a completely specified single- or multi-output PLA.

    Both a full ``.type fr`` table and a conventional ON-set cover are accepted.
    Output don't-cares are rejected because exact equivalence would otherwise be
    undefined without an explicit care set.
    """
    source = Path(path).resolve()
    input_count: int | None = None
    output_count: int | None = None
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    pla_type = "f"
    declared_products: int | None = None
    cubes: list[tuple[int, str, str]] = []

    for line_number, line in _logical_lines(source.read_text(encoding="utf-8")):
        fields = line.split()
        directive = fields[0].lower()
        try:
            if directive == ".i":
                input_count = int(fields[1])
            elif directive == ".o":
                output_count = int(fields[1])
            elif directive == ".ilb":
                inputs = tuple(fields[1:])
            elif directive == ".ob":
                outputs = tuple(fields[1:])
            elif directive == ".type":
                pla_type = fields[1].lower()
            elif directive == ".p":
                declared_products = int(fields[1])
            elif directive in {".e", ".end"}:
                break
            elif directive.startswith("."):
                # Phase/symbolic directives change semantics and must never be
                # silently ignored by an exact frontend.
                raise PlaError(f"unsupported PLA directive {fields[0]} at line {line_number}")
            else:
                if len(fields) != 2:
                    raise PlaError(f"invalid product at line {line_number}: {line}")
                cubes.append((line_number, fields[0], fields[1]))
        except (IndexError, ValueError) as error:
            raise PlaError(f"invalid directive at line {line_number}: {line}") from error

    if input_count is None or output_count is None:
        raise PlaError("PLA must declare .i and .o")
    if max_inputs is not None and input_count > max_inputs:
        raise PlaError(
            f"PLA has {input_count} inputs; exact truth-table limit is {max_inputs}. "
            "Use a bounded window or explicitly raise max_inputs."
        )
    if not inputs:
        inputs = tuple(f"x{index}" for index in range(input_count))
    if not outputs:
        outputs = tuple(f"y{index}" for index in range(output_count))
    if len(inputs) != input_count or len(outputs) != output_count:
        raise PlaError(".ilb/.ob label counts do not match .i/.o")
    if declared_products is not None and declared_products != len(cubes):
        raise PlaError(f".p declares {declared_products} products but {len(cubes)} were read")
    if "d" in pla_type:
        raise PlaError("PLA output don't-care sets are not supported by exact synthesis")
    if pla_type not in {"f", "fr"}:
        raise PlaError(f"unsupported PLA type: {pla_type}")

    rows: list[tuple[int, ...]] = []
    for index in range(1 << input_count):
        bits = f"{index:0{input_count}b}"
        value: list[int | None] = [0 if pla_type == "f" else None] * output_count
        for line_number, in_cube, out_cube in cubes:
            if len(in_cube) != input_count or any(char not in "01-" for char in in_cube):
                raise PlaError(f"invalid input cube at line {line_number}")
            if len(out_cube) != output_count or any(char not in "01-" for char in out_cube):
                raise PlaError(f"invalid output cube at line {line_number}")
            if not _cube_matches(in_cube, bits):
                continue
            for output_index, char in enumerate(out_cube):
                # In a multi-output F/FR cover, '-' means this product does not
                # declare membership for that output; it is not automatically a
                # Boolean don't-care value.
                if char == "-":
                    continue
                bit = int(char)
                if pla_type == "f":
                    if bit:
                        value[output_index] = 1
                else:  # explicit F/R relation
                    old = value[output_index]
                    if old is not None and old != bit:
                        raise PlaError(
                            f"conflicting values for input {bits}, output {outputs[output_index]}"
                        )
                    value[output_index] = bit
        if any(bit is None for bit in value):
            raise PlaError(f"PLA does not specify all outputs for input {bits}")
        rows.append(tuple(int(bit) for bit in value))
    return TruthTable(inputs, outputs, tuple(rows), source)


def evaluate_functions(
    functions: Iterable[BooleanFunction], assignment: Mapping[str, int]
) -> tuple[int, ...]:
    return tuple(function.value_for(assignment) for function in functions)
