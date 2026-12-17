import Std

/-! A deterministic decoder for the public OBIC frames consumed
by the transcript model. The implementation also checks minimum
mode choice, budget, group geometry and numeric bounds. -/
namespace PackingWire
section

structure Cursor where
  bytes : ByteArray
  offset : Nat -- bits

abbrev Read := StateT Cursor Option

def bits (n : Nat) : Read Nat := do
  let s ← get
  guard (s.offset + n ≤ 8*s.bytes.size)
  let mut v := 0
  let pad := s.offset % 8
  for i in [0:(n+pad+7)/8] do
    let j := s.offset / 8 + i
    if h : j < s.bytes.size then
      v := v + (s.bytes[j].toNat <<< (8*i))
    else failure
  set { s with offset := s.offset+n }
  return (v >>> pad) % (1 <<< n)

def align : Read Unit := do
  let n := (8 - (← get).offset % 8) % 8
  guard ((← bits n) = 0)

def fixed (n width : Nat) (minimal : Bool := true) : Read (Array Nat) := do
  guard (width ≤ 32)
  if width = 0 then return Array.replicate n 0
  let mut out := Array.emptyWithCapacity n
  let mut peak := 0
  for _ in [0:n] do
    let v ← bits width
    out := out.push v
    peak := max peak v
  align
  if minimal then guard (peak ≥ 1 <<< (width-1))
  return out

private def unary : Read Nat := do
  for q in [0:8] do
    if (← bits 1) = 1 then return q
  return 8

private def extend (lows ix : Array Nat) (k width base : Nat) : Read (Array Nat) := do
  guard (k + width ≤ 32)
  let high ← fixed ix.size width
  let mut out := lows
  for i in [:ix.size] do
    let j := ix[i]?.getD lows.size
    guard (j < lows.size)
    let top := (high[i]?.getD 0 + base) <<< k
    guard (top < 2^32)
    out := out.modify j (· + top)
  return out

/-- Raw, exception list, exception bitmap and Rice with escapes.
The rank column uses these unsigned words directly. -/
def column (n : Nat) : Read (Array Nat) := do
  guard (0 < n ∧ n ≤ 256)
  let tag ← bits 8
  guard (tag ≤ 128)
  if tag ≤ 32 then return ← fixed n tag
  let mut ix := #[]
  if tag < 97 then
    let k := if tag < 65 then tag-33 else tag-65
    let count ← if tag < 65 then bits 8 else pure 0
    let high ← bits 8
    let lows ← fixed n k false
    if tag < 65 then
      guard (count + 2 ≤ (n+7)/8)
      for _ in [:count] do
        let j ← bits 8
        if let some previous := ix.back? then guard (previous < j)
        ix := ix.push j
    else
      for j in [:n] do
        if (← bits 1) = 1 then ix := ix.push j
      align
      guard (ix.size + 1 ≥ (n+7)/8)
    guard (0 < ix.size ∧ ix.size < n)
    return ← extend lows ix k high 1
  let k := tag-97
  let mut lows ← fixed n k false
  for i in [:n] do
    let q ← unary
    if q = 8 then ix := ix.push i
    else
      let top := q <<< k
      guard (top < 2^32)
      lows := lows.modify i (· + top)
  align
  if ix.isEmpty then return lows
  extend lows ix k (← bits 8) 8

def matrix (rows width : Nat) : Read (Array Nat) := do
  guard (0 < rows ∧ rows ≤ 8192 ∧ 0 < width ∧ width ≤ 15)
  let mut out := Array.replicate (rows*width) 0
  for block in [:(rows+255)/256] do
    let n := min 256 (rows - 256*block)
    for col in [:width] do
      let z ← column n
      for i in [:n] do
        out := out.setIfInBounds ((block*256+i)*width+col) (z[i]?.getD 0)
  return out

structure Group where
  mask : Nat
  starts : Array Nat
  values : Array Nat
  deriving Inhabited, DecidableEq

structure Position where
  ranks : Array Nat
  offsets : Array Nat
  groups : Array Group
  deriving Inhabited, DecidableEq

private def position (rows : Nat) : Read Position := do
  let ranks ← matrix rows 1
  let mut counts := Array.replicate rows 0
  let mut offsets := Array.emptyWithCapacity rows
  let mut size := 0
  for r in ranks do
    guard (r < rows)
    offsets := offsets.push (counts[r]?.getD 0)
    counts := counts.modify r (·+1)
    size := max size (r+1)
  let mut groups : Array Group := #[]
  let mut prev := rows+1
  let mut last := 0
  let mut seen : Std.HashSet Nat := {}
  for r in [:size] do
    let n := counts[r]?.getD 0
    let mask ← bits 16
    guard (0 < mask ∧ mask < 2^15 ∧ 0 < n)
    guard (n < prev ∨ (n = prev ∧ last < mask))
    guard (!seen.contains mask)
    seen := seen.insert mask
    prev := n
    last := mask
    let starts := ((List.range 15).filter (mask.testBit ·)).toArray
    let values ← matrix n starts.size
    groups := groups.push ⟨mask,starts,values⟩
  return ⟨ranks,offsets,groups⟩

/-- Decompression on the frozen input shape, with exact frame exhaustion. -/
def frame (rows n : Nat) (wire : ByteArray) : Option (Array Position) := do
  guard (0 < n ∧ n ≤ 32 ∧ wire.size ≤ 32*2^20)
  let read : Read (Array Position) := do
    guard ((← bits 32) = 0x4349424f)
    guard ((← bits 32) = 1)
    guard ((← bits 64) + 16 = wire.size)
    let mut out := #[]
    for _ in [:n] do out := out.push (← position rows)
    return out
  let (out,state) ← read.run ⟨wire,0⟩
  guard (state.offset = 8*wire.size)
  return out

def signed (word : Nat) : Int :=
  if word % 2 = 0 then ((word/2 : Nat) : Int) else -((word/2 : Nat) : Int)-1

def rank (p : Position) (row : Nat) := p.ranks[row]?.getD 0

def claim (p : Position) (row start : Nat) : Int := Id.run do
  let some g := p.groups[rank p row]? | return 0
  let some offset := p.offsets[row]? | return 0
  let col := g.starts.idxOf start
  if col ≥ g.starts.size then return 0
  return signed (g.values[offset*g.starts.size+col]?.getD 0)

def groupStart (p : Position) (rank width i : Nat) : Option Nat := do
  guard (i < width)
  let g ← p.groups[rank]?
  return ← g.starts.foldl (fun prev j => if j ≤ i then some j else prev) none

def zigzag (n : Int) := if n < 0 then (-2*n-1).toNat else (2*n).toNat

theorem rank_word (x : Nat) : zigzag (signed x) = x := by
  unfold signed zigzag
  split <;> split <;> omega

theorem signed_range (x : Nat) (size : x < 2^32) :
    -(2^31) ≤ signed x ∧ signed x < 2^31 := by
  unfold signed
  split <;> omega

theorem round_trip (z : Int) : signed (zigzag z) = z := by
  unfold signed zigzag
  split <;> split <;> omega

theorem active (p : Position) (row start offset col v : Nat) (g : Group)
    (member : p.groups[rank p row]? = some g)
    (index : p.offsets[row]? = some offset)
    (atCol : g.starts.idxOf start = col) (existsCol : col < g.starts.size)
    (value : g.values[offset*g.starts.size+col]? = some v) :
    claim p row start = signed v := by
  simp [claim,member,index,atCol,Nat.not_le.mpr existsCol,value]

end
end PackingWire
