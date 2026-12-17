import JointPrefix

/-! Disjoint SHA-512 addresses for the indexed algebraic rounds
and recursive openings. The parser chooses from the address alone. -/
namespace IndexedRoute
open OracleAddress TranscriptHistory HashDependencies JointInputs JointPrefix
open ExpansionMasks (octets scheme)
open CheckpointCovers (Probe Replay)
open M31Tower (E16)
open ProductGrammar (fieldKey)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {t : Address → Digest} {db past h : History} {k : ℕ} {prev last : Digest}
    {x : Address} {p : Probe (scheme codec t)} {i : Fin 336}

def Front (x : Address) := ∃ l v j, Valid l ∧ fieldKey .sumcheck l v j x

theorem later {phase : FieldDraw.Phase} {l : List Bool}
    (other : phase ≠ .sumcheck) (ok : Valid l) (key : fieldKey phase l prev k x) : ¬ Front x := by
  rintro ⟨_,_,_,valid,yes⟩
  exact other (FieldDraw.separate ok valid key.1 yes.1 (key.2.symm.trans yes.2)).1

theorem query (u : ExpansionMasks.Key) (m : Fin 4) (v : Digest) :
    ¬ Front (frame (ExpansionMasks.announce u m v) (signal_valid u m v)) := by
  rintro ⟨l,w,j,valid,key⟩
  have eq := injective (signal_valid u m v) (FieldDraw.valid .sumcheck valid w key.1) key.2
  have same := congrArg Event.tag eq
  change octets ("pcs-queries".toList.map Char.toNat) = octets ("field".toList.map Char.toNat) at same
  revert same
  decide +kernel

open CircleSpace (Coeff)

theorem product {n : ℕ} {a b : Coeff E16 n} {sum : E16}
    (hit : ProductGrammar.scan t x n a b sum prev k h = some p) : Front x := by
  induction n generalizing prev k sum h with
  | zero => simp [ProductGrammar.scan] at hit
  | succ n ih =>
    rcases h with _|⟨⟨u,v⟩,_|⟨⟨w,z⟩,rest⟩⟩
    · simp [ProductGrammar.scan] at hit
    · simp [ProductGrammar.scan] at hit
    rw [ProductGrammar.scan] at hit
    obtain ⟨_,_,go⟩ := Option.bind_eq_some_iff.mp hit
    obtain ⟨_,_,go⟩ := Option.bind_eq_some_iff.mp go
    dsimp only at go
    split at go
    · split at go
      · next key => exact ⟨_,_,_,ProductGrammar.label_ok,key⟩
      · cases go
    · obtain ⟨⟨z,w,j,tail⟩,_,go⟩ := Option.bind_eq_some_iff.mp go
      exact ih go

section
variable {I J : Type} [Fintype I] [DecidableEq I] [Fintype J]

omit [DecidableEq I] in
theorem point {n : ℕ} {a : PointGrammar.Tables I J n}
    (hit : PointGrammar.segment t a prev k x h = some p) : Front x := by
  rcases h with _|⟨⟨y,v⟩,rest⟩
  · simp [PointGrammar.segment] at hit
  rw [PointGrammar.segment] at hit
  obtain ⟨_,_,go⟩ := Option.bind_eq_some_iff.mp hit
  dsimp only at go
  split at go
  · split at go
    · split at go
      · next key => exact ⟨_,_,_,PointGrammar.label_ok,key⟩
      · cases go
    · obtain ⟨⟨z,w,j,tail⟩,_,go⟩ := Option.bind_eq_some_iff.mp go
      exact product go
  · cases go

theorem mixing {plan : MixGrammar.Plan I J} {todo done : List I} {w : I → E16}
    (hit : MixGrammar.scan t plan x todo done w prev k h = some (.ask p)) : Front x := by
  induction todo generalizing done w prev k h with
  | nil => simp [MixGrammar.scan] at hit
  | cons i todo ih =>
    rw [MixGrammar.scan] at hit
    split at hit
    · split at hit
      · next key => exact ⟨_,_,_,plan.valid i,key⟩
      · cases hit
    · obtain ⟨⟨z,y,j,tail⟩,_,go⟩ := Option.bind_eq_some_iff.mp hit
      exact ih go

end

theorem algebraic {d : Dispute} (hit : d.segment t last x h = some p) : Front x := by
  unfold Dispute.segment TableShape.run PointGrammar.begin MixGrammar.segment at hit
  obtain ⟨out,read,continued⟩ := Option.bind_eq_some_iff.mp hit
  cases out with
  | ask =>
    cases continued
    exact mixing read
  | finish => exact point continued

open Classical in
def route (f : Decode) (pcs : Grammar t) : Grammar t :=
  fun i x => if Front x then grammar (install t f) i x else pcs i x

variable {f : Decode} {pcs : Grammar t} {d : Dispute}

theorem cover (inst : MixGrammar.Placed (grammar (install t f)) i db past (d.segment t last)) :
    MixGrammar.Placed (route f pcs) i db past (d.segment t last) := by
  intro more addr probe mem hit
  rw [route, ite_eq_left (algebraic hit)]
  exact inst _ addr _ mem hit

theorem before
    (path : Prefix (scheme codec t) first (slice (scheme codec t) db x) x h)
    (run : Runs (scheme codec t) (slice (scheme codec t) db x) (route f pcs i x h) p) :
    (¬ Front x ∧ Runs (scheme codec t) (slice (scheme codec t) db x) (pcs i x h) p) ∨
    Replay (parser (route f pcs)) db (p.pre db) := by
  rw [route] at run
  split at run
  · have cut := slice_sub (scheme codec t) db x
    have sub := List.Subset.trans (visible path) (List.Subset.trans
      (slice_sub (scheme codec t) _ x) cut)
    obtain ⟨past,more,requests,last,bs,read,rfl,_,history,_,ready,inst,hit⟩ :=
      recognized sub (Runs.grow _ run cut)
    obtain ⟨d,_,rfl⟩ := Option.map_eq_some_iff.mp ready
    right
    exact PointGrammar.before (zeros d.low) (zeros d.high) (zeros d.pos)
      d.data.slot d.data.sched d.data.w d.data.inputs d.data.rank d.data.reported
      history (cover inst) d.wrong (List.append_subset.mp sub).2 hit
  · next outside => exact .inl ⟨outside,run⟩

theorem ready {rs : List Request} {bs : List Bytes}
    (ok : check past = some (rs,last))
    (seen : List.Forall₂ (Attached db) rs bs)
    (dec : f i past bs = some d) :
    MixGrammar.Placed (route f pcs) i db past (d.segment t last) :=
  cover (JointPrefix.indexed ok seen dec)

theorem pcs_only (f : Decode) (pcs : Grammar t) (i : Fin 336)
    (h : ¬ Front x) : route f pcs i x = pcs i x := by rw [route, ite_eq_right h]

end
end IndexedRoute
