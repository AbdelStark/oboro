import PcsFrames

/-! Recover the PCS mixing draws in sorted, distinct column order. Only
the symbols and challenge coordinates already bound by the prefix can
affect the pending probe. -/
namespace PcsMix
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers
open M31Tower (E16)
open IndexedClaims ProductGrammar
open MixGrammar (Outcome)
open ExpansionMasks (scheme)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {t : Address → Digest} {db past : History} {k : ℕ} {prev : Digest}
    {g : Grammar t} {tile : Fin 336} {n : ℕ} {A : Type}

structure Plan (s : Layout Address Digest) (A : Type) (n : ℕ) where
  src : Candidate s A
  data : A → Option (Fin n) → E16

variable {p : Plan (scheme codec t) A n} {x y : Fin n → E16} {done todo : List (Fin n)} {i : Fin n}

def probe (p : Plan (scheme codec t) A n) (x : Fin n → E16) (done : List (Fin n)) (i : Fin n) :=
  mixing (scheme codec t) FieldDraw.encode p.src (fun _ => false)
    IndexedSteps.selector p.data x done i

/-- Neither the escape test nor its precondition uses a later scalar. -/
theorem causal (h : ∀ a ∈ done, x a = y a) : probe p x done i = probe p y done i := by
  have eq (z : Fin n → E16) :
      (∀ a ∈ done, z a = x a) = (∀ a ∈ done, z a = y a) := by
    exact propext ⟨fun l a m => (l a m).trans (h a m),
      fun r a m => (r a m).trans (h a m).symm⟩
  simp only [probe, mixing, field, Live, Kills, eq]

theorem valid (i : Fin n) : Valid (u64 i.val) := by
  simp [Valid, u64]

open Classical in
def scan (p : Plan (scheme codec t) A n) (addr : Address) :
    List (Fin n) → List (Fin n) → (Fin n → E16) → Digest → ℕ → History →
      Option (Outcome (Probe (scheme codec t)) (Fin n))
  | [], _, x, c, k, more => some (.finish x c k more)
  | i::todo, done, x, c, k, more =>
    if more = [] then
      if fieldKey .batch (u64 i.val) c k addr then some (.ask (probe p x done i)) else none
    else do
      let (z,w,j,rest) ← FieldDraw.consume OracleAddress.wire .batch (u64 i.val) c k [] more
      scan p addr todo (done ++ [i]) (Function.update x i z) w j rest

/-- The roots and all earlier symbols must already be bound to the prefix. -/
structure Placed (g : Grammar t) (tile : Fin 336) (db past : History)
    (p : Plan (scheme codec t) A n) (todo done : List (Fin n)) (x : Fin n → E16) (prev : Digest) (k : ℕ) : Prop where
  localize : ∀ a, past ⊆ slice (scheme codec t) db a → p.src.Visible db a
  read : ∀ more a q, past ++ more ⊆ slice (scheme codec t) db a →
    scan p a todo done x prev k more = some (.ask q) →
    Runs (scheme codec t) (slice (scheme codec t) db a) (g tile a (past ++ more)) q

variable {used : History} {z : E16} {last : Digest} {j : ℕ}

theorem seen (chain : Chain t db k prev past)
    (inst : Placed g tile db past p (i::todo) done x prev k)
    (r : Round .batch (u64 i.val) prev k used z last j) (sub : used ⊆ db) :
    Draw (parser g) db (probe p x done i) FieldDraw.encode z := by
  apply r.record (i := tile) chain (valid i) sub
  · intro a key mem
    rw [← List.append_nil past] at mem ⊢
    apply inst.read _ a _ mem
    simp only [scan,↓reduceIte,key]
  · intro a v key _
    have ok := FieldDraw.valid .batch (valid i) prev key.1
    have eq : a = frame _ ok := Subtype.ext key.2
    subst a
    have sub' := TranscriptHistory.visible
      (OracleAddress.path chain _ (OracleAddress.linked _ ok t))
    exact visibleMix (inst.localize _ sub') _ _ _ _ _ _ v

theorem advance (inst : Placed g tile db past p (i::todo) done x prev k)
    (r : Round .batch (u64 i.val) prev k used z last j) :
    Placed g tile db (past ++ used) p todo (done ++ [i]) (Function.update x i z) last j := by
  refine ⟨fun a h => inst.localize a (List.append_subset.mp h).1, ?_⟩
  intro more a q mem hit
  rw [List.append_assoc] at mem ⊢
  apply inst.read _ a _ mem
  have ne : used ++ more ≠ [] := by simp [r.nonempty]
  simp only [scan,ne,↓reduceIte,r.read more]
  exact hit

def Draws (g : Grammar t) (db : History) (p : Plan (scheme codec t) A n) (x : Fin n → E16)
    (done : List (Fin n)) :=
  ∀ l i u, done = l ++ i :: u →
    Draw (parser g) db (probe p x l i) FieldDraw.encode (x i)

/-- The last draw discharges the last obligation for every extension
of the assignment. Any other cut belongs to the old prefix. -/
theorem append (pastDraws : Draws g db p x done) (fresh : i ∉ done)
    (draw : Draw (parser g) db (probe p x done i) FieldDraw.encode z) :
    Draws g db p (Function.update x i z) (done ++ [i]) := by
  intro l b u h
  by_cases empty : u = []
  · subst u
    obtain ⟨rfl,h'⟩ := List.append_inj' h rfl
    cases h'
    rw [causal (y := x) (fun a ha =>
      Function.update_of_ne (by rintro rfl; exact fresh ha) _ _), Function.update_self]
    exact draw
  · obtain ⟨v,j,rfl⟩ := (List.eq_nil_or_concat u).resolve_left empty
    rw [List.concat_eq_append, ← List.cons_append, ← List.append_assoc] at h
    obtain ⟨rfl,h'⟩ := List.append_inj' h rfl
    cases h'
    simp only [List.mem_append,List.mem_cons,not_or] at fresh
    rw [causal (y := x) (fun a ha =>
      Function.update_of_ne (by rintro rfl; exact fresh.1 ha) _ _),
      Function.update_of_ne (Ne.symm fresh.2.1)]
    exact pastDraws _ _ _ rfl

def Wrong (g : Grammar t) (db : History) (p : Plan (scheme codec t) A n) :=
  Replay (parser g) db (∀ a, p.src.has db a → ∃ j, p.data a j ≠ 0)

theorem ready (err : Wrong g db p) (draws : Draws g db p x done) :
    Replay (parser g) db ((probe p x done i).pre db) := by
  have start : Replay (parser g) db (∀ a, p.src.has db a →
      Live (mix (fun _ => false) IndexedSteps.selector (p.data a)) x []) := by
    refine Replay.implies err ?_
    intro h a ha
    obtain ⟨j,bad⟩ := h a ha
    obtain ⟨v,nz⟩ := separates (fun _ => false) IndexedSteps.injective bad
    exact ⟨v, by simp, nz⟩
  exact liveAfter [] done start draws

def Justified (g : Grammar t) (db past more : History)
    (p : Plan (scheme codec t) A n) (order : List (Fin n)) :
    Outcome (Probe (scheme codec t)) (Fin n) → Prop
  | .ask q => Wrong g db p → Replay (parser g) db (q.pre db)
  | .finish β c k rest => ∃ used, more = used ++ rest ∧
      Chain t db k c (past ++ used) ∧ Draws g db p β order

theorem replay {a : Address} {more : History} {out : Outcome (Probe (scheme codec t)) (Fin n)}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past p todo done x prev k)
    (draws : Draws g db p x done) (unique : (done ++ todo).Nodup)
    (sub : more ⊆ db) (hit : scan p a todo done x prev k more = some out) :
    Justified g db past more p (done ++ todo) out := by
  induction todo generalizing done past more x prev k with
  | nil =>
    simp only [scan,Option.some.injEq] at hit
    subst out
    rw [List.append_nil,Justified]
    refine ⟨[], rfl, ?_⟩
    rw [List.append_nil]
    exact ⟨chain, draws⟩
  | cons i todo ih =>
    rw [scan] at hit
    split at hit
    · split at hit
      · cases hit
        exact fun err => ready err draws
      · contradiction
    · obtain ⟨⟨z,c,j,tail⟩,read,hit'⟩ := Option.bind_eq_some_iff.mp hit
      obtain ⟨used,rfl,hf,hs,hm⟩ := (FieldDraw.specification _).mp read
      have r : Round .batch (u64 i.val) prev k used z c j := ⟨hf,hs,hm⟩
      obtain ⟨known,extra⟩ := List.append_subset.mp sub
      have fresh : i ∉ done := fun mem =>
        (List.nodup_append.mp unique).2.2 i mem i List.mem_cons_self rfl
      have more := append draws fresh (seen chain inst r known)
      have uniq : (done ++ [i] ++ todo).Nodup := by
        rwa [List.append_assoc,List.singleton_append]
      have result := ih (extend_fields chain (valid i) hf known)
        (advance inst r) more uniq extra hit'
      rw [List.append_assoc,List.singleton_append] at result
      cases out with
      | ask => exact result
      | finish v h m rest =>
        obtain ⟨l,rfl,history,pr⟩ := result
        exact ⟨used ++ l, (List.append_assoc ..).symm,
          by rwa [List.append_assoc] at history, pr⟩

theorem start {a : Address} {more : History} {out : Outcome (Probe (scheme codec t)) (Fin n)}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past p (List.finRange n) [] 0 prev k)
    (sub : more ⊆ db)
    (hit : scan p a (List.finRange n) [] 0 prev k more = some out) :
    Justified g db past more p (List.finRange n) out := by
  exact replay chain inst (by intro l i u h; simp at h)
    (List.nodup_finRange _) sub hit

/-- Minimal field streams, one per deduplicated column. A rejected
limb can add a block but never advances the column counter. -/
inductive Sent (v : Fin n → E16) :
    List (Fin n) → History → Digest → ℕ → Digest → ℕ → Prop where
  | nil {c k} : Sent v [] [] c k c k
  | cons {c k i l used rest u j w m} :
      Round .batch (u64 i.val) c k used (v i) u j →
      Sent v l rest u j w m →
      Sent v (i::l) (used ++ rest) c k w m

theorem received {v : Fin n → E16}
    (sent : Sent v todo used prev k last j) (a : Address) (tail : History)
    (agree : ∀ i, i ∉ todo → x i = v i) :
    scan p a todo done x prev k (used ++ tail) = some (.finish v last j tail) := by
  induction sent generalizing done x with
  | nil =>
    rw [show x = v from funext fun i => agree i (by simp)]
    rfl
  | @cons c k i l used rest u j w m r _ ih =>
    have ne : used ++ (rest ++ tail) ≠ [] := by simp [r.nonempty]
    rw [List.append_assoc,scan,ite_eq_right ne]
    simp only [r.read (rest ++ tail)]
    apply ih
    intro b hb
    by_cases h : b = i
    · simp [h]
    · rw [Function.update_of_ne h, agree b (by simp [h,hb])]

theorem complete {v : Fin n → E16}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past p (List.finRange n) [] 0 prev k)
    (sent : Sent v (List.finRange n) used prev k last j)
    (sub : used ⊆ db) :
    Chain t db j last (past ++ used) ∧ Draws g db p v (List.finRange n) := by
  have hit := received (p := p) (x := 0) (done := []) sent initial []
    (fun i h => (h (List.mem_finRange i)).elim)
  rw [List.append_nil] at hit
  obtain ⟨consumed,eq,result⟩ := start chain inst sub hit
  rw [List.append_nil] at eq
  cases eq
  exact result

open OpeningReplay (Queries Width Radius Bad State)
open PublicCircle (embed)
open CircleSpace (Coeff)
open RowBindings (Index candidate coded)
open IndexedSteps (dot residual)
open CircleSteps (Domain)
open ExpansionMasks (GoodTable)

variable {m u : Fin 4} {d : ℕ}

def input (t : Address → Digest)
    (dom : Domain (PublicCircle.params embed (Width u)) d (Radius u))
    (a : State Address E16 m (d+1+4)) (q : Queries m)
    (r : Reader Address (Index (Width u)) (Coeff E16 4))
    (symbols : Queries.Slot codec t q → E16) :
    Plan (scheme codec t) (Coeff E16 (d+1+4)) (Queries.plan codec t q).length where
  src := candidate (scheme codec t) dom r
  data v := residual a.value a.weights v symbols
    (fun j => CircleGenerator.generator embed (Width m) (d+1+4) (Queries.pick codec t q j))

variable {dom : Domain (PublicCircle.params embed (Width u)) d (Radius u)}
  {a : State Address E16 m (d+1+4)} {q : Queries m}
  {r : Reader Address (Index (Width u)) (Coeff E16 4)}
  {symbols : Queries.Slot codec t q → E16} {good : GoodTable codec t}

theorem visible {b : Address} (seen : Visible (scheme codec t) r db b) :
    (input t dom a q r symbols).src.Visible db b :=
  visibleDecoded seen _ _ (CircleSteps.separated dom) _

/-- At the first mixing challenge the predecessor must either be far,
disagree with a sampled symbol or have the wrong dot product. -/
theorem wrong (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (prev : Replay (parser g) db (Bad (scheme codec t) db embed a))
    (event : Recorded (parser g) db (seed (scheme codec t) a.src (coded embed (Width m) (d+1+4))
        (Radius m) (fun v => a.value = dot a.weights v) (candidate (scheme codec t) dom r)
        (Queries.draw codec t q) (Queries.miss codec t q good)) q.raw)
    (known : ∀ j, Runs (scheme codec t) db (a.src (Queries.pick codec t q j)) (symbols j)) :
    Wrong g db (input t dom a q r symbols) := by
  refine (sampled prev event).implies ?_
  intro h v near
  by_cases ok : a.value = dot a.weights v
  · by_contra! same
    apply h v near ok
    intro i hi
    obtain ⟨j,rfl⟩ := Queries.include_all codec t q i hi
    have eq : symbols j = coded embed (Width m) (d+1+4) v (Queries.pick codec t q j) :=
      sub_eq_zero.mp (same (some j))
    exact (present fn safe (known j)).trans (congrArg some eq)
  · exact ⟨none, sub_ne_zero.mpr ok⟩

end
end PcsMix
