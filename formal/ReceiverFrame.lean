import ReceiverPosition

/-! OBIC version 1. The receiver opens a bounded payload and accepts
only after the requested number of complete positions exhausts it. -/
namespace ReceiverFrame
open PackingWire ReceiverPosition
noncomputable section
set_option maxHeartbeats 670000
set_option maxRecDepth 8192

structure Header (b : ByteArray) : Prop where
  size : 16 ≤ b.size
  budget : b.size ≤ 32*2^20
  signature : ∀ i < 4, (b.data[i]?.getD 0).toNat = [79,66,73,67][i]?.getD 0
  version : (b.data[4]?.getD 0).toNat = 1
  reserved : ∀ i, 5 ≤ i → i < 8 → (b.data[i]?.getD 0).toNat = 0
  declared : BitWindow.little b 8 8 = b.size - 16

variable {b : ByteArray} {rows i j n : ℕ} {s t : Cursor} {rs : List Record}

theorem header (h : Header b) :
    (bits 32).run ⟨b,0⟩ = some (0x4349424f,⟨b,32⟩) ∧
    (bits 32).run ⟨b,32⟩ = some (1,⟨b,64⟩) ∧
    (bits 64).run ⟨b,64⟩ = some (b.size-16,⟨b,128⟩) := by
  have room := h.size
  have first := BitWindow.little_reads (b := b) (n := 4) 0 (by omega)
  have last := BitWindow.little_reads (b := b) (n := 4) 4 (by omega)
  have size := BitWindow.little_reads (b := b) (n := 8) 8 room
  have magic : BitWindow.little b 0 4 = 0x4349424f := by
    simp only [BitWindow.little,Nat.zero_add,h.signature 0 (by decide),h.signature 1 (by decide),
      h.signature 2 (by decide),h.signature 3 (by decide)]
    rfl
  have version : BitWindow.little b 4 4 = 1 := by
    simp only [BitWindow.little,show 4+3=7 by rfl,show 4+2=6 by rfl,show 4+1=5 by rfl,
      Nat.add_zero,h.version,h.reserved 5 (by decide) (by decide),
      h.reserved 6 (by decide) (by decide),h.reserved 7 (by decide) (by decide)]
    rfl
  rw [magic] at first
  rw [version] at last
  rw [h.declared] at size
  exact ⟨BitWindow.read_iff.mpr first,BitWindow.read_iff.mpr last,BitWindow.read_iff.mpr size⟩

inductive Trace (rows : ℕ) : Cursor → List Record → Cursor → Prop where
  | stop {s : Cursor} : Trace rows s [] s
  | more {s u t : Cursor} {r : Record} {rs : List Record} (read : ReadAt rows s u r) (rest : Trace rows u rs t) :
      Trace rows s (r::rs) t

def step (rows _ : ℕ) (ps : Array Position) : Read (ForInStep (Array Position)) := do
  return .yield (ps.push (← position rows))

theorem body (tr : Trace rows s rs t) (j : ℕ) (ps : Array Position) :
    ∃ ys tail, (forIn (List.range' j rs.length) ps (step rows)).run s = some (ys,t) ∧
      ys.toList = ps.toList ++ tail ∧ List.Forall₂ (Matches rows) rs tail := by
  induction tr generalizing j ps with
  | stop =>
    rw [List.length_nil,List.range'_zero,List.forIn_nil]
    exact ⟨_,[],rfl,by simp,.nil⟩
  | @more s u t r rs read _ ih =>
    obtain ⟨p,one,ok⟩ := ReceiverPosition.accepted read
    obtain ⟨ys,tail,run,out,match_tail⟩ := ih (j+1) (ps.push p)
    refine ⟨ys,p::tail,?_,by simpa using out,.cons ok match_tail⟩
    rw [List.length_cons,List.range'_succ,List.forIn_cons,StateT.run_bind]
    have first : (step rows j ps).run s = some (.yield (ps.push p),u) := by
      rw [step,StateT.run_bind,one]; rfl
    rw [first]
    exact run

theorem accepted (h : Header b) (live : 0 < n ∧ n ≤ 32) (length : rs.length = n)
    (tr : Trace rows ⟨b,128⟩ rs t) (end_at : t.offset = 8*b.size) :
    ∃ ps, frame rows n b = some ps ∧ List.Forall₂ (Matches rows) rs ps.toList ∧
      RankOffsets.Positions rows n ps := by
  obtain ⟨ps,tail,run,out,match_tail⟩ := body tr 0 #[]
  have loop : (forIn [:n] #[] (step rows)).run ⟨b,128⟩ = some (ps,t) := by
    rw [Std.Legacy.Range.forIn_eq_forIn_range']
    rw [length] at run
    simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero] using run
  obtain ⟨magic,version,size⟩ := header h
  have room := Nat.sub_add_cancel h.size
  have ok : frame rows n b = some ps := by
    unfold step at loop
    simp only [frame,guard,live.1,live.2,h.budget,true_and,ite_true,StateT.run_bind,
      magic,version,size,room,StateT.run_pure,Option.pure_def,Option.bind_eq_bind,
      Option.bind,loop,end_at]
  exact ⟨ps,ok,by rw [out]; exact match_tail,RankOffsets.decoded ok⟩

theorem signed_injective {a b : Array ℤ} (eq : a.map zigzag = b.map zigzag) : a = b := by
  have inv : signed ∘ zigzag = id := funext round_trip
  have h := congrArg (Array.map signed) eq
  rwa [Array.map_map,Array.map_map,inv,Array.map_id,Array.map_id] at h

theorem same_position {x y : Record} {p : Position} (first : Matches rows x p)
    (last : Matches rows y p) : x = y := by
  have rank_eq : x.ranks = y.ranks := signed_injective (first.ranks.symm.trans last.ranks)
  have size : x.visits.length = y.visits.length := by
    have eq := congrArg Array.size (first.groups.symm.trans last.groups)
    simpa using eq
  have visit_eq : x.visits = y.visits := by
    refine List.ext_getElem size ?_
    intro j h k
    obtain ⟨eq,a⟩ := visit first (List.getElem?_eq_getElem h)
    obtain ⟨eq',b⟩ := visit last (List.getElem?_eq_getElem k)
    have groups := Option.some.inj (eq.symm.trans eq')
    have mask := congrArg PackingWire.Group.mask groups
    have data := signed_injective (congrArg PackingWire.Group.values groups)
    have members := a.trans b.symm
    generalize x.visits[j] = v at mask data members ⊢
    generalize y.visits[j] = w at mask data members ⊢
    cases v; cases w
    simp_all only [GroupVisits.group]
  cases x; cases y
  exact congrArg₂ Record.mk rank_eq visit_eq

theorem same_records {xs ys : List Record} {ps : List Position}
    (first : List.Forall₂ (Matches rows) xs ps)
    (last : List.Forall₂ (Matches rows) ys ps) : xs = ys := by
  induction first generalizing ys with
  | nil => cases last; rfl
  | cons head _ ih =>
    cases last with
    | cons other rest => exact congrArg₂ List.cons (same_position head other) (ih rest)

/-- Replaying the same bytes with the same shape fixes all visitor
records, even when the two loops use different per-position widths. -/
theorem replay {ys : List Record} {u : Cursor}
    (h : Header b) (live : 0 < n ∧ n ≤ 32)
    (len : rs.length = n) (first : Trace rows ⟨b,128⟩ rs t)
    (consumed : t.offset = 8*b.size)
    (size : ys.length = n) (last : Trace rows ⟨b,128⟩ ys u)
    (complete : u.offset = 8*b.size) : rs = ys := by
  obtain ⟨ps,read,pair,_⟩ := accepted h live len first consumed
  obtain ⟨qs,again,other,_⟩ := accepted h live size last complete
  have eq := Option.some.inj (read.symm.trans again)
  subst qs
  exact same_records pair other

end
end ReceiverFrame
