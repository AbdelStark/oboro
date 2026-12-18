import PcsRows

/-! A mixing or row checkpoint may dispatch only after the predecessor
symbols are identified by their raw digest and every required column has
been read along an authenticated path. -/
namespace PcsSymbols
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers
open JointInputs (Read History)
open M31Tower (E16)
open PcsFrames (Kind symbolHead)
open ExpansionMasks (scheme)
open OpeningReplay (Queries Width)
open RowBindings (Index)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {t : Address → Digest} {db : History} {P S : Type} {p : P} {n : ℕ}

open Classical in
def require (v : S) (next : Read P) : Read S → Read P
  | .fail => .fail
  | .done u => if v = u then next else .fail
  | .lookup ptr f => .lookup ptr (fun a => require v next (f a))

theorem required (v : S) (next : Read P) (r : Read S) :
    Runs (scheme codec t) db (require v next r) p ↔
      Runs (scheme codec t) db r v ∧ Runs (scheme codec t) db next p := by
  induction r with
  | fail =>
    rw [require]
    exact ⟨(fun h => by cases h), fun h => by cases h.1⟩
  | done u =>
    rw [require]
    split
    · rename_i h
      cases h
      exact ⟨fun r => ⟨.done _,r⟩,And.right⟩
    · rename_i ne
      refine ⟨(fun h => by cases h), ?_⟩
      rintro ⟨h,_⟩
      cases h
      exact (ne rfl).elim
  | lookup ptr f ih =>
    rw [require]
    constructor
    · intro h
      cases h with
      | @lookup _ _ a _ mem pt rest =>
        obtain ⟨ok,run⟩ := (ih a).mp rest
        exact ⟨.lookup mem pt ok,run⟩
    · rintro ⟨h,run⟩
      cases h with
      | @lookup _ _ a _ mem pt rest =>
        exact .lookup mem pt ((ih a).mpr ⟨rest,run⟩)

def verify (r : Fin n → Read S) (vs : Fin n → S) (next : Read P) :
    List (Fin n) → Read P
  | [] => next
  | i::todo => require (vs i) (verify r vs next todo) (r i)

theorem verified (r : Fin n → Read S) (vs : Fin n → S) (next : Read P) :
    Runs (scheme codec t) db (verify r vs next (List.finRange n)) p ↔
      (∀ j, Runs (scheme codec t) db (r j) (vs j)) ∧ Runs (scheme codec t) db next p := by
  suffices h : ∀ l, Runs (scheme codec t) db (verify r vs next l) p ↔
      (∀ j ∈ l, Runs (scheme codec t) db (r j) (vs j)) ∧ Runs (scheme codec t) db next p by
    simpa using h (List.finRange n)
  intro l
  induction l with
  | nil => simp [verify]
  | cons i l ih => simp only [verify,required,ih,List.forall_mem_cons,and_assoc]

def encoded (level : Fin 3) (vs : Fin n → E16) :=
  symbolHead level n ++ ColumnCells.cells (List.ofFn vs)

def decode (level : Fin 3) (n : ℕ) (u : Address) : Option (Fin n → E16) :=
  (ColumnCells.parse n (u.val.drop (8*14))).bind fun v =>
    if u.val = encoded level v then some v else none

theorem decoded {level : Fin 3} {vs : Fin n → E16} {u : Address} :
    decode level n u = some vs ↔ u.val = encoded level vs := by
  constructor
  · intro hm
    rw [decode,Option.bind_eq_some_iff] at hm
    obtain ⟨v, _, h⟩ := hm
    split at h
    · cases h; assumption
    · contradiction
  · intro eq
    rw [decode, eq, encoded, PcsFrames.symbols, Option.bind_some]
    exact ite_eq_left rfl

variable {m : Fin 4} {q : Queries m} {r : Reader Address (Index (Width m)) E16}
  {level : Fin 3} {y : Address} {v : Digest}
  {next : (Queries.Slot codec t q → E16) → Read P}

def guard (t : Address → Digest) (level : Fin 3) (q : Queries m)
    (r : Reader Address (Index (Width m)) E16) (y : Address)
    (next : (Queries.Slot codec t q → E16) → Read P) : Read P :=
  Kind.symbols.fetch y fun u =>
    match decode level (Queries.plan codec t q).length u with
    | none => .fail
    | some vs => verify (fun j => r (Queries.pick codec t q j)) vs (next vs) (List.finRange _)

theorem guarded :
    Runs (scheme codec t) db (guard t level q r y next) p ↔
      ∃ (u : Address) (vs : Queries.Slot codec t q → E16),
        (u,Kind.symbols.atByte y) ∈ db ∧ u.val = encoded level vs ∧
        (∀ j, Runs (scheme codec t) db (r (Queries.pick codec t q j)) (vs j)) ∧
        Runs (scheme codec t) db (next vs) p := by
  rw [guard,Kind.fetched]
  constructor
  · rintro ⟨u,mem,run⟩
    split at run
    · cases run
    · rename_i vs eq
      exact ⟨u,vs,mem,decoded.mp eq,(verified _ _ _).mp run⟩
  · rintro ⟨u,vs,mem,eq,rest⟩
    refine ⟨u,mem,?_⟩
    rw [decoded.mpr eq]
    exact (verified _ _ _).mpr rest

/-- The selected symbols and the reference to their preimage travel
through the same slice. No unqueried column is assumed available. -/
theorem localize {u a : Address} {vs : Queries.Slot codec t q → E16}
    (seen : (y,v) ∈ slice (scheme codec t) db a)
    (mem : (u,Kind.symbols.atByte y) ∈ db) (eq : u.val = encoded level vs)
    (visible : Visible (scheme codec t) r db a)
    (known : ∀ j, Runs (scheme codec t) db (r (Queries.pick codec t q j)) (vs j))
    (run : Runs (scheme codec t) (slice (scheme codec t) db a) (next vs) p) :
    Runs (scheme codec t) (slice (scheme codec t) db a) (guard t level q r y next) p :=
  guarded.mpr ⟨u,vs,Kind.symbols.reached seen mem,eq,fun j => visible _ _ (known j),run⟩

theorem folded {a : Address} {I : Type} (zs : List E16)
    (src : Reader Address I (CircleSpace.Coeff E16 zs.length))
    (seen : Visible (scheme codec t) src db a) :
    Visible (scheme codec t) (RowBindings.folded zs src) db a := by
  induction zs with
  | nil => exact seen.map (fun v => v 0)
  | cons z zs ih =>
    exact ih (RowBindings.next z src)
      ((seen.map RowBindings.halve).map (CircleSteps.symbol z))

/-- The order of the deduplicated query list, including any repeated
raw draws, is fixed by the authenticated bundle. -/
theorem bundled {source : ℕ} {root : Digest} (zs : List E16)
    {values : ℕ → ColumnCells.Column (2^zs.length)} {u : Address}
    (mem : (u,Kind.symbols.atByte y) ∈ db)
    (valid : ColumnCells.Bundle OracleAddress.wire source db (Width m) root values
      ((Queries.indices codec t q).map Fin.val))
    (eq : u.val = encoded level (fun j => OpeningReplay.foldedValue zs
      (values (Queries.pick codec t q j).val)))
    (run : Runs (scheme codec t) db (next (fun j => OpeningReplay.foldedValue zs
      (values (Queries.pick codec t q j).val))) p) :
    Runs (scheme codec t) db (guard t level q
      (RowBindings.folded zs
        (ColumnCells.reader OracleAddress.wire source (2^zs.length) (Width m) root)) y next) p :=
  guarded.mpr ⟨u,_,mem,eq,OpeningReplay.bundled (scheme codec t) q zs valid,run⟩

end
end PcsSymbols
