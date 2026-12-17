import PcsSymbols

/-! Compose the distinct-column mix with the four row draws.
A continuation sees only a complete reduction. -/
namespace PcsLevel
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

variable {t : Address → Digest} {db past : History} {k : ℕ} {prev : Digest}
    {g : Grammar t} {tile : Fin 336} {m u : Fin 4} {d : ℕ}

abbrev Values (t : Address → Digest) (q : Queries m) := Queries.Slot codec t q → E16
abbrev Reader4 (u : Fin 4) := Reader Address (Index (Width u)) (Coeff E16 4)
abbrev Limits (u : Fin 4) (d : ℕ) :=
  Domain (PublicCircle.params embed (Width u)) d (Radius u)
abbrev Handler (t : Address → Digest) :=
  Address → History → Read (Probe (scheme codec t))

def Installed (g : Grammar t) (tile : Fin 336) (db past : History) (read : Handler t) :=
  ∀ more addr p, past ++ more ⊆ slice (scheme codec t) db addr →
    Runs (scheme codec t) (slice (scheme codec t) db addr) (read addr more) p →
    Runs (scheme codec t) (slice (scheme codec t) db addr) (g tile addr (past ++ more)) p

def Reach (t : Address → Digest) (db past : History) (r : Reader4 u) :=
  ∀ addr, past ⊆ slice (scheme codec t) db addr → Visible (scheme codec t) r db addr

def weights (a : State Address E16 m (d+1+4))
    (q : Queries m) (β : Values t q) :=
  adjusted embed a.weights (Queries.pick codec t q) β

def running {K J : Type} [Field K] [Fintype J] (v : K) (vs β : J → K) :=
  v + ∑ j, vs j * β j

def total (a : State Address E16 m (d+1+4)) (q : Queries m)
    (vs β : Values t q) : E16 := running a.value vs β

abbrev Next (t : Address → Digest) (u : Fin 4) (d : ℕ) :=
  State Address E16 u (d+1) → Digest → ℕ → Handler t

def rows (dom : Limits u d) (cap : Radius u < 87382)
    (a : State Address E16 m (d+1+4)) (q : Queries m) (r : Reader4 u)
    (vs β : Values t q) (next : Next t u d) (prev : Digest) (k : ℕ) : Handler t :=
  fun addr more =>
    match PcsRows.scan t dom cap addr 4 r (weights a q β) (total a q vs β) prev k 0 more with
    | some (.ask p) => .done p
    | some (.finish [z₀,z₁,z₂,z₃] v c j rest) =>
      next (nextState (c := codec) (t := t) embed a q β r ![z₀,z₁,z₂,z₃] v) c j addr rest
    | _ => .fail

def level (dom : Limits u d) (cap : Radius u < 87382)
    (a : State Address E16 m (d+1+4)) (q : Queries m) (r : Reader4 u)
    (vs : Values t q) (next : Next t u d) (prev : Digest) (k : ℕ) : Handler t :=
  fun addr more =>
    match PcsMix.scan (PcsMix.input t dom a q r vs) addr (List.finRange _) [] 0 prev k more with
    | some (.ask p) => .done p
    | some (.finish β c j rest) => rows dom cap a q r vs β next c j addr rest
    | _ => .fail

variable {dom : Limits u d} {cap : Radius u < 87382} {a : State Address E16 m (d+1+4)}
  {q : Queries m} {r : Reader4 u} {vs β : Values t q} {next : Next t u d}
  {used : History} {c : Digest} {j : ℕ}

theorem mixPlaced (vis : Reach t db past r)
    (inst : Installed g tile db past (level dom cap a q r vs next prev k)) :
    PcsMix.Placed g tile db past (PcsMix.input t dom a q r vs) (List.finRange _) [] 0 prev k := by
  refine ⟨fun addr h => PcsMix.visible (vis addr h),?_⟩
  intro more addr p sub hit
  apply inst _ addr _ sub
  rw [level,hit]
  exact .done _

theorem rowPlaced (vis : Reach t db past r)
    (inst : Installed g tile db past (rows dom cap a q r vs β next prev k)) :
    PcsRows.Placed g tile db past dom cap 4 r (weights a q β) (total a q vs β) prev k 0 := by
  refine ⟨vis,?_⟩
  intro more addr p sub hit
  apply inst _ addr _ sub
  rw [rows,hit]
  exact .done _

theorem afterMix
    (inst : Installed g tile db past (level dom cap a q r vs next prev k))
    (sent : PcsMix.Sent β (List.finRange _) used prev k c j) :
    Installed g tile db (past ++ used) (rows dom cap a q r vs β next c j) := by
  intro more addr p sub hit
  rw [List.append_assoc] at sub ⊢
  apply inst _ addr _ sub
  have ok := PcsMix.received (p := PcsMix.input t dom a q r vs) (x := 0)
    (done := []) sent addr more (fun i h => (h (List.mem_finRange i)).elim)
  rw [level,ok]
  exact hit

def successor (a : State Address E16 m (d+1+4)) (q : Queries m) (r : Reader4 u)
    (β : Values t q) (z : Fin 4 → E16) (v : E16) :=
  nextState (c := codec) (t := t) embed a q β r z v

theorem vector (z : Fin 4 → E16) : ![z 0,z 1,z 2,z 3] = z := by
  funext i
  fin_cases i <;> rfl

theorem afterRows {z : Fin 4 → E16} {v : E16}
    (inst : Installed g tile db past (rows dom cap a q r vs β next prev k))
    (sent : PcsRows.Sent 0 used prev k (total a q vs β) (points z) c j v) :
    Installed g tile db (past ++ used) (next (successor a q r β z v) c j) := by
  intro more addr p sub hit
  rw [List.append_assoc] at sub ⊢
  apply inst _ addr _ sub
  have ok := PcsRows.received (t := t) (dom := dom) (cap := cap) sent addr more r (weights a q β)
  change PcsRows.scan t dom cap addr 4 r (weights a q β) _ prev k 0 (used ++ more) = _ at ok
  rw [rows,ok]
  simp only [points,vector]
  exact hit

variable {good : GoodTable codec t}

def selection (good : GoodTable codec t) (dom : Limits u d)
    (a : State Address E16 m (d+1+4)) (q : Queries m) (r : Reader4 u) :=
  seed (scheme codec t) a.src (coded embed (Width m) (d+1+4)) (Radius m)
    (fun v => a.value = dot a.weights v) (candidate (scheme codec t) dom r)
    (Queries.draw codec t q) (Queries.miss codec t q good)

def Known (t : Address → Digest) (db : History)
    (a : State Address E16 m (d+1+4)) (q : Queries m) (vs : Values t q) :=
  ∀ j, Runs (scheme codec t) db (a.src (Queries.pick codec t q j)) (vs j)

/-- For a completed level only the authenticated paths, the recorded
query and the actual field and polynomial streams are needed. -/
theorem complete {z : Fin 4 → E16} {v : E16} {w : Digest} {l : ℕ} {rowLog : History}
    (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (chain : Chain t db k prev past) (vis : Reach t db past r)
    (inst : Installed g tile db past (level dom cap a q r vs next prev k))
    (query : Recorded (parser g) db (selection good dom a q r) q.raw)
    (known : Known t db a q vs)
    (mix : PcsMix.Sent β (List.finRange _) used prev k c j)
    (polys : PcsRows.Sent 0 rowLog c j (total a q vs β) (points z) w l v)
    (sub : used ++ rowLog ⊆ db) :
    Chain t db l w (past ++ (used ++ rowLog)) ∧
    Installed g tile db (past ++ (used ++ rowLog)) (next (successor a q r β z v) w l) ∧
    OpeningReplay.Step embed FieldDraw.encode M31Tower.two good (parser g) db
      dom cap a (successor a q r β z v) := by
  obtain ⟨left,right⟩ := List.append_subset.mp sub
  obtain ⟨ch,draws⟩ := PcsMix.complete chain (mixPlaced vis inst) mix left
  have move := afterMix inst mix
  have reach : Reach t db (past ++ used) r :=
    fun addr h => vis _ (List.append_subset.mp h).1
  obtain ⟨final,checks⟩ := PcsRows.complete fn safe ch (rowPlaced reach move) polys right
  rw [← List.append_assoc]
  refine ⟨final,afterRows move polys,?_⟩
  unfold successor
  refine OpeningReplay.Step.intro q r vs β z v ?_ ?_ ?_ ?_
  · unfold selection at query
    exact query
  · exact known
  · unfold PcsMix.Draws PcsMix.probe PcsMix.input at draws
    exact draws
  · unfold total weights running at checks
    convert checks using 1
    apply Iff.of_eq
    congr! 1

/-- A scan that reached the end of mixing does not inspect the suffix
or the pending address. The same verified prefix can be followed by
any row check. -/
theorem moveMix {A : Type} {n : ℕ} {P : PcsMix.Plan (scheme codec t) A n} {src : Address}
    {x v : Fin n → E16} {todo done : List (Fin n)} {rest more : History}
    (hit : PcsMix.scan P src todo done x prev k more = some (.finish v c j rest)) :
    ∃ log, more = log ++ rest ∧ ∀ addr suffix,
      PcsMix.scan P addr todo done x prev k (log ++ suffix) = some (.finish v c j suffix) := by
  induction todo generalizing done x prev k more with
  | nil =>
    simp only [PcsMix.scan,Option.some.injEq,MixGrammar.Outcome.finish.injEq] at hit
    obtain ⟨rfl,rfl,rfl,rfl⟩ := hit
    exact ⟨[],rfl,fun _ _ => rfl⟩
  | cons i todo ih =>
    rw [PcsMix.scan] at hit
    split at hit
    · split at hit <;> cases hit
    · obtain ⟨⟨z,w,l,tail⟩,read,hit'⟩ := Option.bind_eq_some_iff.mp hit
      obtain ⟨part,rfl,hf,hs,hm⟩ := (FieldDraw.specification _).mp read
      have rnd : ProductGrammar.Round .batch (u64 i.val) prev k part z w l := ⟨hf,hs,hm⟩
      obtain ⟨log,rfl,ok⟩ := ih hit'
      refine ⟨part ++ log,(List.append_assoc ..).symm,?_⟩
      intro addr suffix
      have ne : part ++ (log ++ suffix) ≠ [] := by simp [rnd.nonempty]
      rw [List.append_assoc,PcsMix.scan,ite_eq_right ne]
      simp only [rnd.read (log ++ suffix)]
      exact ok addr suffix

theorem moveRows {I : Type} [Fintype I] {e : ℕ} {cols : I → E16}
    {domain : Domain cols d e} {radius : e < 87382} {h : ℕ}
    {source : Reader Address I (Coeff E16 h)} {v : Coeff E16 (d+1+h)}
    {tgt value : E16} {src : Address} {i : ℕ} {rest more : History} {zs : List E16}
    (hit : PcsRows.scan t domain radius src h source v tgt prev k i more =
      some (.finish zs value c j rest)) :
    ∃ log, more = log ++ rest ∧ ∀ addr suffix,
      PcsRows.scan t domain radius addr h source v tgt prev k i (log ++ suffix) =
        some (.finish zs value c j suffix) := by
  induction h generalizing prev k more tgt i zs with
  | zero =>
    simp only [PcsRows.scan,Option.some.injEq,PcsRows.Outcome.finish.injEq] at hit
    obtain ⟨rfl,rfl,rfl,rfl,rfl⟩ := hit
    exact ⟨[],rfl,fun _ _ => rfl⟩
  | succ h ih =>
    match more with
    | [] => rw [PcsRows.scan] at hit; contradiction
    | (x,b)::more =>
      rw [PcsRows.scan] at hit
      obtain ⟨w,msg,hit⟩ := Option.bind_eq_some_iff.mp hit
      split at hit
      · contradiction
      rename_i good
      have sum : w 0 + w 1 = tgt := by simpa using good
      split at hit
      · split at hit <;> cases hit
      · obtain ⟨⟨z,l,m,tail⟩,read,hit'⟩ := Option.bind_eq_some_iff.mp hit
        obtain ⟨part,rfl,hf,hs,hm⟩ := (FieldDraw.specification _).mp read
        have rnd : ProductGrammar.Round .reduce (JointInputs.u32 i) b (k+1) part z l m := ⟨hf,hs,hm⟩
        obtain ⟨result,got,eq⟩ := Option.bind_eq_some_iff.mp hit'
        change some (PcsRows.push z result) = some _ at eq
        cases result with
        | ask => cases eq
        | finish restZ u x' k' rest' =>
          simp only [PcsRows.push, Option.some.injEq, PcsRows.Outcome.finish.injEq] at eq
          obtain ⟨rfl,rfl,rfl,rfl,rfl⟩ := eq
          obtain ⟨log,rfl,ok⟩ := ih got
          refine ⟨(x,b)::(part ++ log),by simp,?_⟩
          intro addr suffix
          have ne : part ++ (log ++ suffix) ≠ [] := by simp [rnd.nonempty]
          simp [PcsRows.scan,msg,sum,ne,rnd.read (log ++ suffix),ok,PcsRows.push]


def Source {n : ℕ} (t : Address → Digest) (db past : History)
    (a : State Address E16 m n) :=
  ∀ addr, past ⊆ slice (scheme codec t) db addr → Visible (scheme codec t) a.src db addr

def Sound {n : ℕ} (g : Grammar t) (tile : Fin 336) (db : History)
    (proceed : State Address E16 m n → Digest → ℕ → Handler t) :=
  ∀ {a : State Address E16 m n} {past more : History} {k : ℕ} {prev addr p},
    Chain t db k prev past → Source t db past a →
    Installed g tile db past (proceed a prev k) →
    Replay (parser g) db (Bad (scheme codec t) db embed a) →
    more ⊆ db → Runs (scheme codec t) db (proceed a prev k addr more) p →
    Replay (parser g) db (p.pre db)

theorem rowPrefix {more : History} {addr : Address} {p : Probe (scheme codec t)}
    (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (small : Width m ≤ 30) (size : Width u ≤ 30) (pos : 0 < Width u)
    (width : d+1+4 ≤ Width m) (cont : Sound g tile db next)
    (chain : Chain t db k prev past) (vis : Reach t db past r)
    (inst : Installed g tile db past (rows dom cap a q r vs β next prev k))
    (bad : Replay (parser g) db (RowBindings.Wrong (scheme codec t) db
      (PublicCircle.params embed (Width u)) (Radius u) d 4 r (weights a q β) (total a q vs β)))
    (sub : more ⊆ db) (run : Runs (scheme codec t) db (rows dom cap a q r vs β next prev k addr more) p) :
    Replay (parser g) db (p.pre db) := by
  rw [rows] at run
  split at run
  · rename_i probe ask
    cases run
    exact PcsRows.replay fn safe chain (rowPlaced vis inst) sub ask bad
  · rename_i z₀ z₁ z₂ z₃ v c j rest hit
    obtain ⟨log,rfl,ch,full⟩ := PcsRows.replay fn safe chain (rowPlaced vis inst) sub hit
    obtain ⟨log',eq,again⟩ := moveRows hit
    have same := List.append_cancel_right eq
    subst log'
    let z := ![z₀,z₁,z₂,z₃]
    have place : Installed g tile db (past ++ log) (next (successor a q r β z v) c j) := by
      intro suffix x probe inc runs
      rw [List.append_assoc] at inc ⊢
      apply inst _ x _ inc
      rw [rows,again]
      exact runs
    have reach : Source t db (past ++ log) (successor a q r β z v) :=
      fun x h => PcsSymbols.folded (points z) r (vis x (List.append_subset.mp h).1)
    refine cont ch reach place ?_ (List.append_subset.mp sub).2 run
    have checks := PcsRows.unpack full rfl
    have ok := RowBindings.successor embed (encode := FieldDraw.encode) (two := M31Tower.two)
      (cap := cap) (finalValue := v) dom fn safe small size pos (points z) width
      r a.weights (Queries.pick codec t q) β bad
    have test : RowBindings.Checks (parser g) db FieldDraw.encode M31Tower.two dom cap
        (points z) r (weights a q β) (total a q vs β) v := by
      convert checks using 1
      apply Iff.of_eq
      congr! 1
    have out := ok test
    unfold successor nextState Bad
    convert out using 1
  · cases run

/-- A partial level can only lead to a mixing probe, a row
probe, or the continuation with the entire reduction checked. -/
theorem before {more : History} {addr : Address} {p : Probe (scheme codec t)}
    (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (small : Width m ≤ 30) (size : Width u ≤ 30) (pos : 0 < Width u)
    (width : d+1+4 ≤ Width m) (cont : Sound g tile db next)
    (chain : Chain t db k prev past) (vis : Reach t db past r)
    (inst : Installed g tile db past (level dom cap a q r vs next prev k))
    (bad : Replay (parser g) db (Bad (scheme codec t) db embed a))
    (query : Recorded (parser g) db (selection good dom a q r) q.raw)
    (known : Known t db a q vs) (sub : more ⊆ db)
    (run : Runs (scheme codec t) db (level dom cap a q r vs next prev k addr more) p) :
    Replay (parser g) db (p.pre db) := by
  rw [level] at run
  split at run
  · rename_i probe ask
    cases run
    exact PcsMix.start chain (mixPlaced vis inst) sub ask (PcsMix.wrong (good := good) fn safe bad query known)
  · rename_i β c j rest hit
    obtain ⟨log,rfl,ch,draws⟩ := PcsMix.start chain (mixPlaced vis inst) sub hit
    obtain ⟨log',eq,again⟩ := moveMix hit
    have same := List.append_cancel_right eq
    subst log'
    have place : Installed g tile db (past ++ log) (rows dom cap a q r vs β next c j) := by
      intro suffix x probe inc runs
      rw [List.append_assoc] at inc ⊢
      apply inst _ x _ inc
      rw [level,again]
      exact runs
    have reach : Reach t db (past ++ log) r :=
      fun x h => vis _ (List.append_subset.mp h).1
    refine rowPrefix fn safe small size pos width cont ch reach place ?_
      (List.append_subset.mp sub).2 run
    unfold selection at query
    unfold PcsMix.Draws PcsMix.probe PcsMix.input at draws
    have ready := RowBindings.combined embed (dom := dom) (encode := FieldDraw.encode)
      small width r a.weights a.value bad query
      (Queries.pick codec t q) (Queries.include_all codec t q)
      vs (fun i => present fn safe (known i)) β (List.finRange _) List.mem_finRange draws
    unfold total running weights
    convert ready using 1
  · cases run

end
end PcsLevel
