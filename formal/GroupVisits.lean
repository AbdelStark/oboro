import MemberScan
import BlockMatrix

/-! Lift accepted mask reads and signed matrices in receiver order to
the group loop of the wire model. -/
namespace GroupVisits
open PackingWire MemberScan
noncomputable section
set_option maxHeartbeats 620000
set_option maxRecDepth 8192

def marks (m : ℕ) := (List.range 15).filter (m.testBit ·)
def ones (m : ℕ) := (List.range 16).countP (m.testBit ·)

variable {m w n rows j : ℕ}

theorem count (fits : m < 2^15) : ones m = (marks m).length := by
  rw [ones,List.countP_eq_length_filter,show 16 = Nat.succ 15 by rfl,List.range_succ,
    List.filter_append]
  simp [marks,Nat.testBit_lt_two_pow fits]

theorem width (nonzero : 0 < m) (fits : m < 2^15) : 0 < ones m ∧ ones m ≤ 15 := by
  rw [count fits]
  refine ⟨?_,by simpa [marks] using List.length_filter_le (m.testBit ·) (List.range 15)⟩
  by_contra fail
  have empty : marks m = [] := List.length_eq_zero_iff.mp (Nat.eq_zero_of_not_pos fail)
  have zero : m = 0 := by
    refine Nat.eq_of_testBit_eq fun i => ?_
    by_cases inside : i < 15
    · simp only [Nat.zero_testBit,Bool.eq_false_iff]
      intro hit
      have present : i ∈ marks m := List.mem_filter.mpr ⟨List.mem_range.mpr inside,hit⟩
      simp [empty] at present
    · have h := fits.trans_le (Nat.pow_le_pow_right (by decide : 0 < 2) (le_of_not_gt inside))
      simp [Nat.testBit_lt_two_pow h]
  omega

structure Visit where
  mask : ℕ
  members : List ℕ
  data : Array ℤ

def group (v : Visit) : PackingWire.Group :=
  ⟨v.mask,(marks v.mask).toArray,v.data.map zigzag⟩

abbrev Previous := Option (ℕ × ℕ)

def ordered (prev : Previous) (n m : ℕ) : Prop :=
  ∀ old key, prev = some (old,key) → ¬(old < n ∨ (old = n ∧ m ≤ key))

def before (rows : ℕ) (prev : Previous) := prev.getD (rows+1,0)

theorem earlier {prev : Previous} (bound : n ≤ rows) (order : ordered prev n m) :
    n < (before rows prev).1 ∨ (n = (before rows prev).1 ∧ (before rows prev).2 < m) := by
  cases prev with
  | none => exact Or.inl (Nat.lt_succ_of_le bound)
  | some p =>
    obtain ⟨old,key⟩ := p
    have := order old key rfl
    simp only [before,Option.getD_some]
    omega

def next (s : Cursor) := {s with offset := s.offset+16}

def unpack (n w : ℕ) (s t : Cursor) (v : Array ℤ) :=
  BlockMatrix.Blocks n w 0 ((n+255)/256) s (Array.replicate (n*w) 0) t v

/-- Only the guards needed by the structural decoder are required here. -/
inductive Visits (xs : Members) (w : ℕ) :
    ℕ → Previous → List ℕ → Cursor → List Visit → Cursor → Prop where
  | stop {prev seen s} : Visits xs w xs.size prev seen s [] s
  | more {j prev seen s u t v rest}
      (hit : xs[j]? = some v.members)
      (live : 0 < v.members.length)
      (bits_ok : BitWindow.Reads s.bytes s.offset 16 v.mask)
      (nonzero : 0 < v.mask)
      (extent : v.mask >>> w = 0)
      (order : ordered prev v.members.length v.mask)
      (fresh : v.mask ∉ seen)
      (read : unpack v.members.length (ones v.mask) (next s) u v.data)
      (later : Visits xs w (j+1) (some (v.members.length,v.mask)) (v.mask :: seen) u rest t) :
      Visits xs w j prev seen s (v::rest) t

abbrev State := Array PackingWire.Group × ℕ × ℕ × Std.HashSet ℕ

def step (counts : Array ℕ) (j : ℕ) (state : State) : Read (ForInStep State) := do
  let (gs,prev,last,seen) := state
  let n := counts[j]?.getD 0
  let mask ← bits 16
  guard (0 < mask ∧ mask < 2^15 ∧ 0 < n)
  guard (n < prev ∨ (n = prev ∧ last < mask))
  guard (!seen.contains mask)
  let starts := (marks mask).toArray
  let values ← matrix n starts.size
  return .yield (gs.push ⟨mask,starts,values⟩,n,mask,seen.insert mask)

def records (h : Std.HashSet ℕ) (seen : List ℕ) := ∀ j, j ∈ h ↔ j ∈ seen

variable {xs : Members} {counts : Array ℕ} {prev : Previous} {seen : List ℕ}
    {s u t : Cursor} {vs : List Visit} {v : Visit} {h : Std.HashSet ℕ}

theorem remember (mask : ℕ) (same : records h seen) :
    records (h.insert mask) (mask::seen) := by
  intro i
  rw [Std.HashSet.mem_insert,same,List.mem_cons,beq_iff_eq,eq_comm (a := mask)]

def refer (xs : Members) (rows : ℕ) (counts : Array ℕ) :=
  ∀ (j : ℕ) (members : List ℕ), xs[j]? = some members →
    counts[j]? = some members.length ∧ members.length ≤ rows

theorem single (gs : Array PackingWire.Group) (shape : rows ≤ 8192) (small : w ≤ 15)
    (bounds : refer xs rows counts) (same : records h seen)
    (hit : xs[j]? = some v.members)
    (live : 0 < v.members.length)
    (bits_ok : BitWindow.Reads s.bytes s.offset 16 v.mask)
    (nonzero : 0 < v.mask)
    (extent : v.mask >>> w = 0)
    (order : ordered prev v.members.length v.mask)
    (fresh : v.mask ∉ seen)
    (read : unpack v.members.length (ones v.mask) (next s) u v.data) :
    (step counts j (gs,(before rows prev).1,(before rows prev).2,h)).run s =
      some (.yield (gs.push (group v),v.members.length,v.mask,h.insert v.mask),u) := by
  obtain ⟨index,bound⟩ := bounds j _ hit
  have fits := ((RankOffsets.mask_test _ _).mp extent).trans_le
    (Nat.pow_le_pow_right (by decide : 0 < 2) small)
  have matrix_ok := (BlockMatrix.accepted
    ⟨live,bound.trans shape,width nonzero fits⟩ read).1
  have mask_ok : (bits 16).run s = some (v.mask,next s) := BitWindow.read_iff.mpr bits_ok
  have unused : h.contains v.mask = false := Bool.eq_false_iff.mpr fun he =>
    fresh ((same _).mp (Std.HashSet.contains_iff_mem.mp he))
  have in_order := earlier bound order
  rw [count fits] at matrix_ok
  simp only [step,StateT.run_bind,mask_ok,Option.bind_eq_bind,Option.bind,index,
    Option.getD_some,guard,nonzero,fits,live,true_and,ite_true,StateT.run_pure,Option.pure_def,
    in_order,unused,Bool.not_false,List.size_toArray,matrix_ok]
  rfl

theorem length (tr : Visits xs w j prev seen s vs t) : j + vs.length = xs.size := by
  induction tr with
  | stop => rfl
  | more _ _ _ _ _ _ _ _ _ ih => rw [List.length_cons]; omega

theorem across (shape : rows ≤ 8192) (small : w ≤ 15) (bounds : refer xs rows counts)
    (tr : Visits xs w j prev seen s vs t) (gs : Array PackingWire.Group) (same : records h seen) :
    ∃ out, (forIn (List.range' j vs.length)
      (gs,(before rows prev).1,(before rows prev).2,h) (step counts)).run s = some (out,t) ∧
        out.1.toList = gs.toList ++ vs.map group := by
  induction tr generalizing gs h with
  | stop =>
    rw [List.length_nil,List.range'_zero,List.forIn_nil]
    exact ⟨_,rfl,by simp⟩
  | @more j prev seen s u t v rest hit live bits_ok nz extent order fresh read later ih =>
    have head := single gs shape small bounds same hit live bits_ok nz extent order fresh read
    obtain ⟨out,run,res⟩ := ih (gs.push (group v)) (remember v.mask same)
    rw [List.length_cons,List.range'_succ,List.forIn_cons,StateT.run_bind,head]
    exact ⟨out,run,by simpa using res⟩

theorem read (shape : rows ≤ 8192) (small : w ≤ 15) (bounds : refer xs rows counts)
    (tr : Visits xs w 0 none [] s vs t) :
    ∃ out, (forIn [:xs.size] ((#[],rows+1,0,{}):State) (step counts)).run s = some (out,t) ∧
      out.1 = (vs.map group).toArray := by
  obtain ⟨out,run,res⟩ := across shape small bounds tr #[] (h := {}) (by intro j; simp)
  have size := length tr
  refine ⟨out,?_,?_⟩
  · rw [Std.Legacy.Range.forIn_eq_forIn_range']
    simp only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero]
    rw [Nat.zero_add] at size
    rw [size] at run
    exact run
  · simp only [List.nil_append] at res
    rw [← res,Array.toArray_toList]

end
end GroupVisits
