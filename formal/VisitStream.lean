import GridBytes
import SignedBlocks

/-! Read one authenticated OBIC frame in the order of its raw BF16 inputs.
The member lists are built backwards and reversed once per rank. -/
namespace VisitStream
open PackingWire
open PanelStream (Row Panel)
section
set_option maxHeartbeats 590000
set_option maxRecDepth 8192

abbrev Members := Array (List Nat)
abbrev Visit := Nat × List Nat × Array Int
abbrev Record := Array Int × List Visit
abbrev Previous := Option (Nat × Nat)

def gather : Nat → Members → List Nat → Members
  | _,a,[] => a.map List.reverse
  | i,a,r::rs =>
    let next := (a ++ Array.replicate (r+1-a.size) []).modify r (i :: ·)
    gather (i+1) next rs

def ordered (old : Previous) (n mask : Nat) : Bool :=
  match old with
  | none => true
  | some (r,m) => decide (n < r ∨ n = r ∧ m < mask)

def groups (xs : Members) (w : Nat) :
    Nat → Nat → Previous → Std.HashSet Nat → Read (List Visit)
  | _,0,_,_ => pure []
  | j,n+1,prev,seen => do
    let members := xs[j]?.getD []
    let m ← bits 16
    guard (0 < members.length ∧ 0 < m ∧ m >>> w = 0)
    guard (ordered prev members.length m && !seen.contains m)
    let zs ← SignedBlocks.read members.length ((List.range 16).countP (m.testBit ·))
    let vs ← groups xs w (j+1) n (some (members.length,m)) (seen.insert m)
    return (m,members,zs)::vs

def positions (r k d : Nat) : List Row → Read (List Record)
  | [] => pure []
  | x::xs => do
    guard (GridBytes.check k x)
    let ranks ← SignedBlocks.read r 1
    let ids := (ranks.map zigzag).toList
    guard (ids.all (· < r))
    let a := gather 0 #[] ids
    let visits ← groups a (d+x.digits.val-1) 0 a.size none {}
    let rest ← positions r k d xs
    return (ranks,visits)::rest

def header (b : ByteArray) : Bool :=
  decide (16 ≤ b.size ∧ b.size ≤ 32*2^20) &&
  (List.range 8).all (fun i =>
    GridBytes.octet b i == [79,66,73,67,1,0,0,0][i]?.getD 0) &&
  ((bits 64).run ⟨b,64⟩).any (fun a => a.1 + 16 == b.size)

def frame (r k d : Nat) (p : Panel) : Option (List Record) := do
  guard (0 < p.rows.length ∧ p.rows.length ≤ 32)
  guard (header p.frame)
  let (rs,t) ← (positions r k d p.rows).run ⟨p.frame,128⟩
  guard (t.offset = 8*p.frame.size)
  return rs

theorem insert (a : Members) (r i : Nat) :
    ((a ++ Array.replicate (r+1-a.size) []).modify r (i :: ·)).map List.reverse =
    (a.map List.reverse ++ Array.replicate (r+1-(a.map List.reverse).size) []).modify r
      (· ++ [i]) := by
  have move (b : Members) :
      (b.modify r (i :: ·)).map List.reverse = (b.map List.reverse).modify r (· ++ [i]) := by
    refine Array.ext_getElem? fun j => ?_
    rw [Array.getElem?_map,Array.getElem?_modify,Array.getElem?_modify,Array.getElem?_map]
    split
    · cases b[j]? <;> simp [List.reverse_cons]
    · rfl
  rw [move,Array.map_append,Array.map_replicate,Array.size_map]
  rfl

theorem fields {b : ByteArray} (ok : header b = true) :
    (16 ≤ b.size ∧ b.size ≤ 32*2^20) ∧
    (∀ i, i < 8 → (b.data[i]?.getD 0).toNat = [79,66,73,67,1,0,0,0][i]?.getD 0) ∧
    BitWindow.little b 8 8 = b.size - 16 := by
  simp only [header,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true,
    List.mem_range,beq_iff_eq,Option.any_eq_true] at ok
  obtain ⟨⟨size,bytes⟩,⟨v,t⟩,read,len⟩ := ok
  refine ⟨size,?_,?_⟩
  · intro j pos
    have room : j < b.size := by omega
    rw [Array.getElem?_eq_getElem (show j < b.data.size from room)]
    have val := bytes j pos
    rw [GridBytes.octet,dite_eq_left room] at val
    exact val
  · have eq : v = BitWindow.little b 8 8 :=
      BitWindow.on_wire read (BitWindow.little_reads (b := b) (n := 8) 8 size.1)
    rw [← eq]
    change v + 16 = b.size at len
    omega


end
end VisitStream
