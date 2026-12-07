"""SAS XPORT version 5 transport files: reader and writer.

The 2025 BRFSS data are distributed as an XPORT file; the table builder reads it with this module, which
needs numpy and the standard library. Layout (SAS technical note TS-140, "The record layout of a SAS transport dataset"):

  library header   three 80-byte records: the LIBRARY header record, then 'SAS     SAS     SASLIB  '
                   with the SAS version, operating system and creation time, then the modification time
  member header    the MEMBER header record (namestr length at bytes 74-77, '0140'), the DSCRPTR header
                   record, two 80-byte descriptor records (data set name, version, times, label, type)
  namestr          the NAMESTR header record with the variable count at bytes 54-57, then one 140-byte
                   NAMESTR per variable (big-endian), padded with blanks to a multiple of 80 bytes
  observations     the OBS header record, then fixed-length observations, padded with blanks to a
                   multiple of 80 bytes; a further member, if any, starts with its own MEMBER header

Numeric values are IBM System/370 hexadecimal floating point, big-endian, 2 to 8 bytes (truncated on
the right): sign bit, 7-bit excess-64 base-16 exponent, 56-bit fraction. A SAS missing value has the
first byte '.', 'A'-'Z' or '_' and zero bytes after it. Character values are blank-padded on the right.

Reading. ``ibm_to_ieee`` converts with one correct rounding (the fraction as float64, then an exact
power-of-two scaling); every IBM value that came from an IEEE float64 converts back exactly. Missing
values become NaN and their code ('.', 'A'-'Z', '_') is returned separately. The trailing blank padding
is told apart from data as SAS readers do: an all-blank observation that starts inside the final 80
bytes is padding. The writer refuses a file whose last observation would be ambiguous in that way.

Writing (for synthetic test files). ``ieee_to_ibm`` is exact for every float64 whose magnitude lies in the
IBM range [16**-65, 16**63); outside that range, or for non-finite values other than NaN (written as
missing), it raises.
"""

from __future__ import annotations

import math
import mmap
import struct
from dataclasses import dataclass, field

import numpy as np

RECORD = 80
NAMESTR_LENGTH = 140
_PREFIX = b"HEADER RECORD*******"
LIBRARY_HEADER = _PREFIX + b"LIBRARY HEADER RECORD!!!!!!!" + b"0" * 30 + b"  "
MEMBER_HEADER = _PREFIX + b"MEMBER  HEADER RECORD!!!!!!!" + b"000000000000000001600000000140" + b"  "
DSCRPTR_HEADER = _PREFIX + b"DSCRPTR HEADER RECORD!!!!!!!" + b"0" * 30 + b"  "
OBS_HEADER = _PREFIX + b"OBS     HEADER RECORD!!!!!!!" + b"0" * 30 + b"  "
NAMESTR_STRUCT = struct.Struct(">hhhh8s40s8shhh2s8shhl52s")
MISSING_CODES = tuple(".ABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_MISSING_BYTES = np.array([ord(c) for c in MISSING_CODES], dtype=np.uint8)
IBM_MIN = 16.0 ** -65
IBM_LIMIT = 2.0 ** 252  # 16 ** 63

assert NAMESTR_STRUCT.size == NAMESTR_LENGTH
assert all(len(h) == RECORD for h in (LIBRARY_HEADER, MEMBER_HEADER, DSCRPTR_HEADER, OBS_HEADER))


class XportError(ValueError):
    """The file or the data to write breaks the XPORT version 5 layout."""


# ----------------------------------------------------------------------------- IBM floating point

def ieee_to_ibm(value):
    """Exact 8-byte IBM representation of a finite float64 in the IBM range (or zero)."""
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        raise XportError("non-finite values have no IBM representation; write NaN as a SAS missing value")
    sign = 0x80 if math.copysign(1.0, value) < 0 else 0
    if value == 0.0:
        return bytes([sign]) + bytes(7)
    magnitude = abs(value)
    if magnitude < IBM_MIN or magnitude >= IBM_LIMIT:
        raise XportError(f"{value!r} lies outside the IBM floating-point range")
    mantissa, exponent = math.frexp(magnitude)        # magnitude = mantissa * 2**exponent, 0.5 <= mantissa < 1
    e16 = -((-exponent) // 4)                         # ceil(exponent / 4)
    shift = 56 + exponent - 4 * e16 - 53              # 0..3
    fraction = int(mantissa * (1 << 53)) << shift     # exact: mantissa has at most 53 significant bits
    if not (1 << 52) <= fraction < (1 << 56):
        raise XportError("internal IBM normalization error")
    biased = e16 + 64
    if not 0 <= biased <= 127:
        raise XportError(f"{value!r} lies outside the IBM exponent range")
    return bytes([sign | biased]) + fraction.to_bytes(7, "big")


def missing_bytes(code, length=8):
    """The bytes of a SAS missing value with the given code."""
    if code not in MISSING_CODES:
        raise XportError(f"unknown SAS missing code {code!r}")
    return code.encode("ascii") + bytes(length - 1)


def ibm_to_ieee(raw):
    """Convert an (n, length) uint8 array of big-endian IBM values (length 2..8) to float64, and return
    the missing codes ('' where not missing)."""
    raw = np.asarray(raw, dtype=np.uint8)
    if raw.ndim != 2 or not 2 <= raw.shape[1] <= 8:
        raise XportError("IBM numeric fields are 2 to 8 bytes")
    padded = np.zeros((raw.shape[0], 8), dtype=np.uint8)
    padded[:, :raw.shape[1]] = raw
    words = padded.view(">u8").reshape(-1).astype(np.uint64)
    first = padded[:, 0]
    fraction = words & np.uint64(0x00FFFFFFFFFFFFFF)
    exponent = ((words >> np.uint64(56)) & np.uint64(0x7F)).astype(np.int64)
    negative = (words >> np.uint64(63)) == 1
    magnitude = np.ldexp(fraction.astype(np.float64), 4 * (exponent - 64) - 56)
    value = np.where(negative, -magnitude, magnitude)
    is_missing = (fraction == 0) & np.isin(first, _MISSING_BYTES)
    codes = np.full(raw.shape[0], "", dtype="<U1")
    if is_missing.any():
        codes[is_missing] = np.array([chr(b) for b in first[is_missing]])
        value[is_missing] = np.nan
    return value, codes


# ----------------------------------------------------------------------------- variables and members

@dataclass
class Variable:
    name: str
    kind: str            # 'num' or 'char'
    length: int
    position: int
    number: int
    label: str = ""
    format: str = ""
    informat: str = ""


@dataclass
class Member:
    name: str
    label: str
    type: str
    sas_version: str
    os: str
    created: str
    modified: str
    variables: list
    observation_length: int
    data_offset: int
    data_bytes: int
    observations: int

    def variable(self, name):
        for v in self.variables:
            if v.name == name:
                return v
        raise KeyError(name)


@dataclass
class Column:
    """A column to write. ``values`` holds floats (NaN = missing '.') for 'num', strings for 'char';
    ``missing`` optionally gives a SAS missing code per row ('' for a present value)."""
    name: str
    values: list
    kind: str = "num"
    length: int = 8
    label: str = ""
    missing: list | None = None


@dataclass
class XportData:
    member: Member
    numeric: dict = field(default_factory=dict)    # name -> float64 array (NaN where missing)
    missing: dict = field(default_factory=dict)    # name -> array of missing codes ('' where present)
    character: dict = field(default_factory=dict)  # name -> list of str (trailing blanks removed)


def _text(raw):
    """A header field as text without trailing blanks and NUL bytes."""
    return raw.decode("latin-1").rstrip(" \x00")


def _field(text, length):
    """Text as a blank-padded header field of `length` bytes."""
    data = text.encode("latin-1")
    if len(data) > length:
        raise XportError(f"{text!r} is longer than {length} bytes")
    return data.ljust(length, b" ")


def _parse_members(buffer):
    """The members of a mapped XPORT file, read from their header records."""
    if bytes(buffer[0:RECORD]) != LIBRARY_HEADER:
        raise XportError("not a SAS XPORT version 5 file (library header record differs)")
    first = bytes(buffer[RECORD:2 * RECORD])
    if first[0:24] != b"SAS     SAS     SASLIB  ":
        raise XportError("library descriptor record differs")
    offset = 3 * RECORD
    members = []
    size = len(buffer)
    while offset < size:
        header = bytes(buffer[offset:offset + RECORD])
        if not header.startswith(_PREFIX + b"MEMBER  HEADER RECORD!!!!!!!"):
            raise XportError(f"member header record expected at byte {offset}")
        namestr_length = int(header[74:78])
        if namestr_length not in (136, 140):
            raise XportError(f"unsupported NAMESTR length {namestr_length}")
        if not bytes(buffer[offset + RECORD:offset + 2 * RECORD]).startswith(_PREFIX + b"DSCRPTR HEADER RECORD"):
            raise XportError("descriptor header record expected")
        first_descriptor = bytes(buffer[offset + 2 * RECORD:offset + 3 * RECORD])
        second_descriptor = bytes(buffer[offset + 3 * RECORD:offset + 4 * RECORD])
        nh = bytes(buffer[offset + 4 * RECORD:offset + 5 * RECORD])
        if not nh.startswith(_PREFIX + b"NAMESTR HEADER RECORD"):
            raise XportError("NAMESTR header record expected")
        count = int(nh[54:58])
        start = offset + 5 * RECORD
        variables = []
        for i in range(count):
            raw = bytes(buffer[start + i * namestr_length:start + (i + 1) * namestr_length]).ljust(NAMESTR_LENGTH, b"\0")
            (ntype, _nhfun, nlng, nvar0, nname, nlabel, nform, _nfl, _nfd, _nfj, _nfill, niform, _nifl, _nifd,
             npos, _rest) = NAMESTR_STRUCT.unpack(raw)
            kind = {1: "num", 2: "char"}.get(ntype)
            if kind is None:
                raise XportError(f"unknown variable type {ntype}")
            if kind == "num" and not 2 <= nlng <= 8:
                raise XportError("numeric variables are 2 to 8 bytes")
            variables.append(Variable(_text(nname), kind, nlng, npos, nvar0, _text(nlabel), _text(nform),
                                      _text(niform)))
        namestr_bytes = count * namestr_length
        start += namestr_bytes + (-namestr_bytes) % RECORD
        if bytes(buffer[start:start + RECORD]) != OBS_HEADER:
            raise XportError("observation header record expected")
        data_offset = start + RECORD
        observation_length = sum(v.length for v in variables)
        if sorted((v.position, v.length) for v in variables) != _contiguous(variables):
            raise XportError("variable positions do not tile the observation")
        next_member = buffer.find(_PREFIX + b"MEMBER  HEADER RECORD!!!!!!!", data_offset)
        while next_member != -1 and (next_member - data_offset) % RECORD:
            next_member = buffer.find(_PREFIX + b"MEMBER  HEADER RECORD!!!!!!!", next_member + 1)
        end = size if next_member == -1 else next_member
        data_bytes = end - data_offset
        n_obs = data_bytes // observation_length if observation_length else 0
        while n_obs > 0 and n_obs * observation_length - observation_length > data_bytes - RECORD:
            last = bytes(buffer[data_offset + (n_obs - 1) * observation_length:data_offset + n_obs * observation_length])
            if last.strip(b" "):
                break
            n_obs -= 1
        members.append(Member(name=_text(first_descriptor[8:16]), label=_text(second_descriptor[32:72]),
                              type=_text(second_descriptor[72:80]), sas_version=_text(first_descriptor[24:32]),
                              os=_text(first_descriptor[32:40]), created=_text(first_descriptor[64:80]),
                              modified=_text(second_descriptor[0:16]), variables=variables,
                              observation_length=observation_length,
                              data_offset=data_offset, data_bytes=data_bytes, observations=n_obs))
        offset = end
    return members


def _contiguous(variables):
    """The (position, length) pairs of variables laid end to end in position order."""
    out, position = [], 0
    for v in sorted(variables, key=lambda v: v.position):
        out.append((position, v.length))
        position += v.length
    return out


def read_members(path):
    """Member and variable descriptions of an XPORT file (header records only; no observation read)."""
    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buffer:
        return _parse_members(buffer)


def read_xport(path, columns=None, member=None):
    """Read the named columns (all when None) of one member (the first when None)."""
    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buffer:
        members = _parse_members(buffer)
        chosen = members[0] if member is None else next(m for m in members if m.name == member)
        names = [v.name for v in chosen.variables] if columns is None else list(columns)
        rows = np.frombuffer(buffer, dtype=np.uint8, count=chosen.observations * chosen.observation_length,
                             offset=chosen.data_offset).reshape(chosen.observations, chosen.observation_length)
        out = XportData(member=chosen)
        for name in names:
            v = chosen.variable(name)
            block = np.array(rows[:, v.position:v.position + v.length])
            if v.kind == "num":
                out.numeric[name], out.missing[name] = ibm_to_ieee(block)
            else:
                out.character[name] = [bytes(r).decode("latin-1").rstrip(" ") for r in block]
        del rows
    return out


# ----------------------------------------------------------------------------- writer

def _numeric_bytes(value, code, length):
    """A numeric value (or missing code) as `length` IBM bytes; refuses a value that needs more bytes."""
    if code:
        return missing_bytes(code, length)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return missing_bytes(".", length)
    full = ieee_to_ibm(value)
    if any(full[length:]):
        raise XportError(f"{value!r} needs more than {length} bytes")
    return full[:length]


def write_xport(path, columns, *, member="DUMMY", label="", created="10NOV26:00:00:00", sas_version="9.4",
                os_name="X64_10PR"):
    """Write one member with the given columns to a new file (used for synthetic test files)."""
    if not columns:
        raise XportError("a member needs at least one variable")
    n = len(columns[0].values)
    names = set()
    for c in columns:
        if len(c.values) != n or (c.missing is not None and len(c.missing) != n):
            raise XportError("every column needs one value per observation")
        if not 1 <= len(c.name) <= 8 or c.name in names:
            raise XportError(f"variable names are 1-8 characters and unique: {c.name!r}")
        names.add(c.name)
        if c.kind == "num" and not 2 <= c.length <= 8:
            raise XportError("numeric variables are 2 to 8 bytes")
        if c.kind not in ("num", "char"):
            raise XportError("kind is 'num' or 'char'")
    library = (LIBRARY_HEADER
               + _field("SAS", 8) + _field("SAS", 8) + _field("SASLIB", 8) + _field(sas_version, 8)
               + _field(os_name, 8) + b" " * 24 + _field(created, 16)
               + _field(created, 16) + b" " * 64)
    descriptor = (MEMBER_HEADER + DSCRPTR_HEADER
                  + _field("SAS", 8) + _field(member, 8) + _field("SASDATA", 8) + _field(sas_version, 8)
                  + _field(os_name, 8) + b" " * 24 + _field(created, 16)
                  + _field(created, 16) + b" " * 16 + _field(label, 40) + _field("", 8))
    namestr_header = _PREFIX + b"NAMESTR HEADER RECORD!!!!!!!" + b"000000" + f"{len(columns):04d}".encode() + b"0" * 20 + b"  "
    namestrs, position = b"", 0
    for number, c in enumerate(columns, start=1):
        namestrs += NAMESTR_STRUCT.pack(1 if c.kind == "num" else 2, 0, c.length, number, _field(c.name, 8),
                                        _field(c.label, 40), _field("", 8), 0, 0, 0, b"\0\0", _field("", 8), 0, 0,
                                        position, b"\0" * 52)
        position += c.length
    namestrs += b" " * ((-len(namestrs)) % RECORD)
    observation_length = position
    body = bytearray()
    for i in range(n):
        for c in columns:
            code = c.missing[i] if c.missing is not None else ""
            if c.kind == "num":
                body += _numeric_bytes(c.values[i], code, c.length)
            else:
                text = "" if c.values[i] is None else str(c.values[i])
                if text != text.rstrip(" "):
                    raise XportError("character values may not end in blanks (they would not round-trip)")
                body += _field(text, c.length)
    if n and observation_length < RECORD and not bytes(body[-observation_length:]).strip(b" "):
        raise XportError("the last observation is all blanks and would read as padding")
    body += b" " * ((-len(body)) % RECORD)
    with open(path, "xb") as handle:
        handle.write(library + descriptor + namestr_header + namestrs + OBS_HEADER + bytes(body))
    return observation_length
