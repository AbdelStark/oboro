import PcsLevel

/-! The query probe is determined by the recorded barrier, the raw
preimage it references and the public query address. -/
namespace PcsBarrier
open PcsFrames PcsLevel
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers
open JointInputs (Read History)
open M31Tower (E16)
open ExpansionMasks (scheme GoodTable)
open OpeningReplay (Queries Width Radius State Bad points nextState)
open RowBindings (Index adjusted candidate coded)
open CircleSteps (Domain)
open CircleSpace (Coeff)
open PublicCircle (embed)
open IndexedSteps (dot)
noncomputable section
set_option maxHeartbeats 900000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512
local instance : Fintype E16 := @Fintype.ofFinite E16 M31Tower.finite


variable {t : Address → Digest} {db past : History} {k : ℕ} {prev v : Digest}
    {g : Grammar t} {tile : Fin 336} {m : Fin 4} {n : ℕ}
    {good : GoodTable codec t} {a : State Address E16 m n}
    {q : Queries m} {x y z : Address}

abbrev ReadCandidate (t : Address → Digest) (n : ℕ) :=
  Address → Candidate (scheme codec t) (Coeff E16 n)

abbrev Continue (t : Address → Digest) (m : Fin 4) :=
  Address → Queries m → Handler t

open Classical in
def choose (m : Fin 4) (v : Digest) (n : ℕ) (x : Address) (w : Digest) : Option (Queries m) :=
  if h : ∃ q : Queries m, KeyAt m v n x q.key ∧ q.raw = w then some h.choose else none

theorem chosen {w : Digest} :
    choose m v k x w = some q ↔ KeyAt m v k x q.key ∧ q.raw = w := by
  constructor
  · intro eq
    unfold choose at eq
    split at eq
    · rename_i h
      cases eq
      exact h.choose_spec
    · contradiction
  · intro ok
    have haveOne : ∃ q : Queries m, KeyAt m v k x q.key ∧ q.raw = w := ⟨q,ok⟩
    rw [choose,dite_eq_left haveOne]
    have keys := PcsFrames.single haveOne.choose_spec.1 ok.1
    have answers := haveOne.choose_spec.2.trans ok.2.symm
    suffices ∀ r : Queries m, r.key = q.key → r.raw = q.raw → r = q from
      congrArg some (this _ keys answers)
    rintro ⟨key,_,raw⟩
    cases q
    simp
    exact And.intro

def probe (good : GoodTable codec t) (a : State Address E16 m n)
    (read : ReadCandidate t n) (z : Address) (q : Queries m) :=
  seed (scheme codec t) a.src (coded embed (Width m) n) (Radius m)
    (fun u => a.value = dot a.weights u) (read z)
    (Queries.draw codec t q) (Queries.miss codec t q good)

def pending (q : Queries m) : Queries m := { q with raw := fun _ => false }

theorem blind (read : ReadCandidate t n) :
    probe good a read z (pending q) = probe good a read z q := rfl

open Classical in
def gate (good : GoodTable codec t) (a : State Address E16 m n)
    (read : ReadCandidate t n) (next : Continue t m) (prev : Digest) (k : ℕ) : Handler t :=
  fun addr more =>
    match more with
    | [] => .fail
    | (y,v)::rest =>
      if (Kind.root m).check prev k y then
        (Kind.root m).fetch y fun z =>
          match rest with
          | [] =>
            match choose m v (k+1) addr (fun _ => false) with
            | none => .fail
            | some q => .done (probe good a read z q)
          | (x,w)::tail =>
            match choose m v (k+1) x w with
            | none => .fail
            | some q => next z q addr tail
      else .fail

variable {read : ReadCandidate t n} {next : Continue t m}

/-- The current root must make every support of the new candidate
available in the slice that contains this barrier. -/
def Local (t : Address → Digest) (m : Fin 4) (db : History)
    (read : ReadCandidate t n) :=
  ∀ {y z : Address} {v : Digest} {addr : Address},
    (y,v) ∈ slice (scheme codec t) db addr →
    (z,(Kind.root m).atByte y) ∈ db → (read z).Visible db addr

theorem ordered (chain : Chain t db k prev past)
    (barrier : (Kind.root m).check prev k y) (mem : (y,v) ∈ db)
    (idx : KeyAt m v (k+1) x q.key) :
    past ++ [(y,v)] ⊆ slice (scheme codec t) db x := by
  rw [idx.2.2.2]
  exact TranscriptHistory.visible
    (path ((Kind.root m).extend chain barrier mem) _
      (OracleAddress.linked (ExpansionMasks.announce q.key m v) (signal_valid q.key m v) t))

theorem complete (chain : Chain t db k prev past)
    (source : Source t db past a) (candidate : Local t m db read)
    (inst : Installed g tile db past (gate good a read next prev k))
    (barrier : (Kind.root m).check prev k y) (mem : (y,v) ∈ db)
    (raw : (z,(Kind.root m).atByte y) ∈ db)
    (idx : KeyAt m v (k+1) x q.key) (queried : (x,q.raw) ∈ db) :
    Recorded (parser g) db (probe good a read z q) q.raw ∧
    Chain t db (count q) (endAt t q) (past ++ [(y,v),(x,q.raw)]) ∧
    Installed g tile db (past ++ [(y,v),(x,q.raw)]) (next z q) := by
  have slice0 := ordered chain barrier mem (q := q) idx
  have ask : choose m v (k+1) x (fun _ => false) = some (pending q) :=
    chosen.mpr ⟨idx,rfl⟩
  have run : Runs (scheme codec t) (slice (scheme codec t) db x)
      (g tile x (past ++ [(y,v)])) (probe good a read z q) := by
    apply inst _ x _ slice0
    rw [gate,ite_eq_left barrier]
    refine (Kind.root m).fetched.mpr ⟨z,(Kind.root m).reached
      (slice0 (List.mem_append_right _ (List.mem_singleton_self _))) raw,?_⟩
    rw [ask]
    exact .done _
  obtain ⟨got,ch⟩ := PcsFrames.receipt chain barrier mem (q := q) idx queried
    (g := g) (tile := tile) (fun _ => run) (fun seen =>
      visibleSeed (source x (List.append_subset.mp slice0).1) (candidate seen raw)
        _ _ _ _ _ _)
  refine ⟨got,ch,?_⟩
  intro more addr p sub hit
  rw [List.append_assoc] at sub ⊢
  apply inst _ addr _ sub
  have seen := sub (List.mem_append_right _ (List.mem_append_left _ (List.mem_cons_self ..)))
  change (y,v) ∈ slice (scheme codec t) db addr at seen
  have yes : choose m v (k+1) x q.raw = some q := chosen.mpr ⟨idx,rfl⟩
  simp only [gate,List.cons_append,List.nil_append,ite_eq_left barrier]
  refine (Kind.root m).fetched.mpr ⟨z,(Kind.root m).reached seen raw,?_⟩
  rw [yes]
  exact hit

def ContinueSound (g : Grammar t) (tile : Fin 336) (db : History)
    (good : GoodTable codec t) (a : State Address E16 m n)
    (read : ReadCandidate t n) (next : Continue t m) :=
  ∀ {past rest : History} {q : Queries m} {y z addr v p},
    (y,v) ∈ past → (z,(Kind.root m).atByte y) ∈ db →
    Chain t db (count q) (endAt t q) past → Source t db past a →
    Installed g tile db past (next z q) →
    Replay (parser g) db (Bad (scheme codec t) db embed a) →
    Recorded (parser g) db (probe good a read z q) q.raw →
    rest ⊆ db → Runs (scheme codec t) db (next z q addr rest) p →
    Replay (parser g) db (p.pre db)

/-- The barrier probe itself asks whether the incoming claim is
wrong. To reach any later probe its challenge must be recorded. -/
theorem before {more : History} {addr : Address} {p : Probe (scheme codec t)}
    (chain : Chain t db k prev past)
    (source : Source t db past a) (candidate : Local t m db read)
    (inst : Installed g tile db past (gate good a read next prev k))
    (bad : Replay (parser g) db (Bad (scheme codec t) db embed a))
    (cont : ContinueSound g tile db good a read next)
    (sub : more ⊆ db)
    (run : Runs (scheme codec t) db (gate good a read next prev k addr more) p) :
    Replay (parser g) db (p.pre db) := by
  match more with
  | [] => rw [gate] at run; cases run
  | (y,v)::rest =>
    rw [gate] at run
    split at run
    · rename_i barrier
      obtain ⟨z,raw,hit⟩ := (Kind.root m).fetched.mp run
      match rest with
      | [] =>
        simp only at hit
        split at hit
        · cases hit
        · cases hit
          exact bad
      | (x,w)::tail =>
        simp only at hit
        split at hit
        · cases hit
        · rename_i q got
          obtain ⟨idx,rfl⟩ := chosen.mp got
          simp only [List.cons_subset] at sub
          obtain ⟨seen,ch,place⟩ :=
            complete chain source candidate inst barrier sub.1 raw (q := q) idx sub.2.1
          refine cont (List.mem_append_right _ (List.mem_cons_self ..)) raw ch
            (fun a h => source a (List.append_subset.mp h).1) place bad seen sub.2.2 hit
    · cases run

end
end PcsBarrier
