import PcsBarrier

/-! Connect a successor root, a query and its authenticated symbols
to one complete level of folding or a prefix of that level. -/
namespace PcsTransition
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
    {g : Grammar t} {tile : Fin 336} {src : ℕ} {l : Fin 3} {d : ℕ}
    {dom : Limits l.succ d} {cap : Radius l.succ < 87382}
    {good : GoodTable codec t} {a : State Address E16 l.castSucc (d+1+4)}
    {next : Next t l.succ d} {q : Queries l.castSucc}
    {x y z : Address}

/-- Only the next root is needed. A malformed descriptor cannot
enlarge the cover. The accepted path supplies its actual bytes. -/
def reader (src : ℕ) (l : Fin 3) (z : Address) : Reader4 l.succ :=
  ColumnCells.reader OracleAddress.wire (src + l.val + 1) 16 (Width l.succ)
    (ReachableColumns.get z.val 145)

def decode (t : Address → Digest) (src : ℕ) (l : Fin 3) (dom : Limits l.succ d) :
    PcsBarrier.ReadCandidate t (d+1+4) :=
  fun z => candidate (scheme codec t) dom (reader src l z)

theorem localRoot : PcsBarrier.Local t l.castSucc db (decode t src l dom) := by
  intro y z v addr seen raw
  have vis := columns (m := l.castSucc) seen raw (i := 145) (by decide)
    rfl (src + l.val + 1) 16 (Width l.succ)
  exact visibleDecoded vis _ _ (CircleSteps.separated dom) _

theorem reached (mem : (y,v) ∈ past) (raw : (z,(Kind.root l.castSucc).atByte y) ∈ db) :
    Reach t db past (reader src l z) := by
  intro addr sub
  exact columns (m := l.castSucc) (sub mem) raw (i := 145) (by decide)
    rfl (src + l.val + 1) 16 (Width l.succ)

open Classical in
def bind (src : ℕ) (l : Fin 3) (dom : Limits l.succ d) (cap : Radius l.succ < 87382)
    (next : Next t l.succ d) (a : State Address E16 l.castSucc (d+1+4)) :
    PcsBarrier.Continue t l.castSucc :=
  fun z q addr more =>
    match more with
    | [] => .fail
    | (u,w)::rest =>
      if Kind.symbols.check (endAt t q) (count q) u then
        PcsSymbols.guard t l q a.src u fun vs =>
          level dom cap a q (reader src l z) vs next w (count q+1) addr rest
      else .fail

def process (good : GoodTable codec t) (src : ℕ) (l : Fin 3)
    (dom : Limits l.succ d) (cap : Radius l.succ < 87382) (next : Next t l.succ d) :
    State Address E16 l.castSucc (d+1+4) → Digest → ℕ → Handler t :=
  fun a => PcsBarrier.gate good a (decode t src l dom) (bind src l dom cap next a)

theorem linked {u w : Address} {h : Digest} {vs : Values t q}
    (chain : Chain t db (count q) (endAt t q) past)
    (source : Source t db past a)
    (inst : Installed g tile db past (bind src l dom cap next a z q))
    (ok : Kind.symbols.check (endAt t q) (count q) u)
    (mem : (u,h) ∈ db) (symbol : (w,Kind.symbols.atByte u) ∈ db)
    (encoded : w.val = PcsSymbols.encoded l vs) (known : Known t db a q vs) :
    Chain t db (count q+1) h (past ++ [(u,h)]) ∧
    Installed g tile db (past ++ [(u,h)])
      (level dom cap a q (reader src l z) vs next h (count q+1)) := by
  refine ⟨Kind.symbols.extend chain ok mem,?_⟩
  intro more addr p sub hit
  rw [List.append_assoc] at sub ⊢
  apply inst _ addr _ sub
  have seen : (u,h) ∈ slice (scheme codec t) db addr :=
    sub (List.mem_append_right _ (List.mem_append_left _ (List.mem_singleton_self _)))
  simp only [List.singleton_append,bind,ite_eq_left ok]
  exact PcsSymbols.localize seen symbol encoded
    (source addr (List.append_subset.mp sub).1) known hit

theorem before (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (small : Width l.castSucc ≤ 30) (size : Width l.succ ≤ 30) (pos : 0 < Width l.succ)
    (width : d+1+4 ≤ Width l.castSucc) (cont : Sound g tile db next) :
    Sound g tile db (process good src l dom cap next) := by
  intro a past more k prev addr p chain source inst bad sub run
  refine PcsBarrier.before chain source localRoot inst bad ?_ sub run
  intro hist rest q y z addr v p mem raw ch prevSrc attached wrong sampled tail check
  match rest with
  | [] => rw [bind] at check; cases check
  | (u,h)::rest =>
    rw [bind] at check
    split at check
    · rename_i ok
      obtain ⟨w,vs,symbol,encoded,known,run⟩ := PcsSymbols.guarded.mp check
      rw [List.cons_subset] at tail
      obtain ⟨after,place⟩ := linked ch prevSrc attached ok tail.1 symbol encoded known
      have reach : Reach t db (hist ++ [(u,h)]) (reader src l z) :=
        reached (List.mem_append_left _ mem) raw
      exact PcsLevel.before (good := good) fn safe small size pos width cont
        after reach place wrong sampled known tail.2 run
    · cases check

/-- The witness contains the public messages and their opening
checks. There is no assumed placement or recorded-probe premise. -/
inductive Sent (t : Address → Digest) (db : History) (src : ℕ) (l : Fin 3)
    (a : State Address E16 l.castSucc (d+1+4)) (prev : Digest) (k : ℕ) :
    History → State Address E16 l.succ (d+1) → Digest → ℕ → Prop where
  | intro (q : Queries l.castSucc) (vs β : Values t q) (zs : Fin 4 → E16) (value : E16)
      (y z x u w : Address) (v h c last : Digest) (j limit : ℕ) (used log : History)
      (barrier : (Kind.root l.castSucc).check prev k y) (mem : (y,v) ∈ db)
      (raw : (z,(Kind.root l.castSucc).atByte y) ∈ db)
      (idx : KeyAt l.castSucc v (k+1) x q.key) (queried : (x,q.raw) ∈ db)
      (ok : Kind.symbols.check (endAt t q) (count q) u)
      (seen : (u,h) ∈ db) (symbol : (w,Kind.symbols.atByte u) ∈ db)
      (encoded : w.val = PcsSymbols.encoded l vs) (known : Known t db a q vs)
      (mix : PcsMix.Sent β (List.finRange _) used h (count q+1) c j)
      (polys : PcsRows.Sent 0 log c j (total a q vs β) (points zs) last limit value)
      (sub : used ++ log ⊆ db) :
      Sent t db src l a prev k ([(y,v),(x,q.raw),(u,h)] ++ (used ++ log))
        (successor a q (reader src l z) β zs value) last limit

theorem complete {log : History} {b : State Address E16 l.succ (d+1)}
    {last : Digest} {limit : ℕ}
    (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (chain : Chain t db k prev past) (source : Source t db past a)
    (inst : Installed g tile db past (process good src l dom cap next a prev k))
    (sent : Sent t db src l a prev k log b last limit) :
    Chain t db limit last (past ++ log) ∧ Source t db (past ++ log) b ∧
    Installed g tile db (past ++ log) (next b last limit) ∧
    OpeningReplay.Step embed FieldDraw.encode M31Tower.two good (parser g) db dom cap a b := by
  cases sent with
  | intro q vs β zs value y z x u w v h c last j limit used log
      barrier mem raw idx queried ok seen symbol encoded known mix polys sub =>
    obtain ⟨query,ch,place⟩ :=
      PcsBarrier.complete chain source localRoot inst barrier mem raw (q := q) idx queried
    have vis : Source t db (past ++ [(y,v),(x,q.raw)]) a :=
      fun addr h => source _ (List.append_subset.mp h).1
    obtain ⟨after,here⟩ := linked ch vis place ok seen symbol encoded known
    have reach : Reach t db ((past ++ [(y,v),(x,q.raw)]) ++ [(u,h)]) (reader src l z) :=
      reached (List.mem_append_left _ (List.mem_append_right _ (List.mem_cons_self ..))) raw
    obtain ⟨final,there,step⟩ :=
      PcsLevel.complete (good := good) fn safe after reach here query known mix polys sub
    have active : Source t db
        (((past ++ [(y,v),(x,q.raw)]) ++ [(u,h)]) ++ (used ++ log))
        (successor a q (reader src l z) β zs value) :=
      fun addr inc => PcsSymbols.folded (points zs) _ (reach _ (List.append_subset.mp inc).1)
    rw [List.append_assoc,List.append_assoc] at final active there
    exact ⟨final,active,there,step⟩

end
end PcsTransition
