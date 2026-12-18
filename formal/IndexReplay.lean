import IndexEvents

/-! A successful chronological byte scan gives the raw root and query
records and every expansion block in the four-level PCS replay. -/
namespace IndexReplay
open WireOctets (view)
open ChallengeFrames (digest)
open ChallengeReplay (key log)
open FieldStream (Block Tape)
open IndexStream (expand)
open ExpansionMasks (blocks shape)
open PcsFrames (Kind KeyAt)
open OpeningReplay (Queries Width)
open QueryFrames (Blocks Draw)
open RowBindings (Index)
open JointInputs (History)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {m : Fin 4} {seq n : ℕ} {prev root : Block} {l : Tape} {r : IndexStream.Result}

theorem expanded (q : Queries m) (right : q.key.val.2.1 = if m = 3 then 1 else 0)
    (pos : seq + (n+1) = PcsFrames.count q)
    (scan : expand m n seq prev l = some r)
    {tape : History} (sub : log l ⊆ tape) :
    ∃ xs : List (Index (Width m)), r.1 = xs.map Fin.val ∧
      Blocks tape q n (digest prev) xs (digest r.2.1) := by
  induction n generalizing seq prev l r with
  | zero =>
    match l with
    | [] => simp [expand] at scan
    | (x,z)::t =>
      rw [expand] at scan
      split at scan
      · rename_i eq
        cases scan
        subst x
        refine ⟨_,?_,Blocks.last _ _ ?_⟩
        · dsimp only
          rw [(IndexEvents.shape_eq m).2.2]
          exact IndexEvents.masked (shape m).finalSize z
        · rw [← IndexEvents.index_frame q (seq := seq) (n := 0) prev (by exact pos) right]
          exact sub List.mem_cons_self
      · contradiction
  | succ n ih =>
    match l with
    | [] => simp [expand] at scan
    | (x,z)::t =>
      rw [expand] at scan
      split at scan
      · rename_i eq
        subst x
        obtain ⟨u,go,rfl⟩ := Option.map_eq_some_iff.mp scan
        obtain ⟨xs,answer,next⟩ := ih (by omega : seq+1+(n+1) = PcsFrames.count q)
          go (fun _ a => sub (List.mem_cons_of_mem _ a))
        have seen := sub (a := (key (IndexStream.indices m prev (seq+1)),digest z))
          List.mem_cons_self
        rw [IndexEvents.index_frame q prev (n := n+1)
          (by unfold PcsFrames.count at pos; omega) right] at seen
        refine ⟨_,?_,Blocks.step _ _ seen next⟩
        dsimp only
        rw [List.map_append,← answer,IndexEvents.masked (le_refl 8)]
      · contradiction

theorem ready (m : Fin 4) (raw v : Block) (n : ℕ)
    (room : n+2+(IndexStream.whole m+1) < 2^64) :
    ∃ q : Queries m, q.raw = digest raw ∧
      KeyAt m (digest v) (n+1) (key (IndexStream.seed m v (n+2))) q.key ∧
      PcsFrames.count q = n+2+((shape m).whole+1) := by
  rw [(IndexEvents.shape_eq m).2.1] at room
  have cap := (shape m).rounds
  let k : ExpansionMasks.Key :=
    ⟨(⟨n+2,by omega⟩, if m = 3 then 1 else 0,
      ⟨m.val,by omega⟩, ⟨(shape m).whole+1,by omega⟩),room⟩
  let q : Queries m := ⟨k,⟨rfl,rfl⟩,digest raw⟩
  exact ⟨q,rfl,IndexEvents.seed_frame q (n := n+1) v rfl rfl,rfl⟩

/-- All recorded frames can live on a longer tape. The counter, payload root,
raw choices, deduplicated plan and final digest belong to this exact prefix. -/
theorem replay (scan : IndexStream.read m prev root seq l = some r)
    {tape : History} (sub : log l ⊆ tape) :
    ∃ (y x : OracleAddress.Address) (v : FieldPrefix.Digest)
      (q : Queries m) (xs : List (Index (Width m))),
      (Kind.root m).check (digest prev) seq y ∧
      (Kind.root m).atByte y = digest root ∧ (y,v) ∈ tape ∧
      KeyAt m v (seq+1) x q.key ∧ (x,q.raw) ∈ tape ∧
      PcsFrames.count q = seq + (l.length - r.2.2.length) ∧ r.1 = xs.map Fin.val ∧
      Blocks tape q (shape m).whole q.raw xs (digest r.2.1) ∧
      Draw tape q (xs.toFinset.sort (· ≤ ·)) (digest r.2.1) := by
  have used := (IndexStream.consumed scan).2.1
  obtain ⟨room,v,w,t,link,go⟩ := IndexStream.first scan
  obtain ⟨q,raw,atSeed,cnt⟩ := ready m w v seq room
  obtain ⟨check,rootEq⟩ := IndexEvents.root_check (m := m) prev root
    (n := seq) (by omega)
  rw [(IndexEvents.shape_eq m).2.1] at go used
  rw [link] at sub
  have suffix : log t ⊆ tape :=
    fun _ a => sub (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ a))
  obtain ⟨xs,answer,steps⟩ := expanded q atSeed.2.2.1 cnt.symm go suffix
  rw [← raw] at steps
  refine ⟨_,_,_,q,xs,check,rootEq,sub List.mem_cons_self,atSeed,?_,by omega,
    answer,steps,xs,steps,rfl⟩
  rw [raw]
  exact sub (List.mem_cons_of_mem _ List.mem_cons_self)

theorem ordered {w : ℕ} (xs : List (Index w)) :
    (xs.toFinset.sort (· ≤ ·)).map Fin.val = (xs.map Fin.val).toFinset.sort (· ≤ ·) := by
  let f : Index w ↪ ℕ := ⟨Fin.val,Fin.val_injective⟩
  have eq : xs.toFinset.map f = (xs.map Fin.val).toFinset := by
    ext x
    simp [f]
  calc
    _ = (xs.toFinset.map f).sort (· ≤ ·) :=
      Finset.map_sort f xs.toFinset (· ≤ ·) (· ≤ ·) (fun _ _ _ _ => Iff.rfl)
    _ = _ := by rw [eq]

/-- With the same table agreement used by QueryFrames, extend the ordinary
chain by two records and advance the counter by every consumed event. -/
theorem advance {db past : History} {t : OracleAddress.Address → FieldPrefix.Digest}
    (chain : OracleAddress.Chain t db seq (digest prev) past)
    (scan : IndexStream.read m prev root seq l = some r)
    {tape : History} (sub : log l ⊆ tape) (mem : tape ⊆ db)
    (agree : QueryFrames.Matches tape t) :
    ∃ (q : Queries m) (y x : OracleAddress.Address) (v : FieldPrefix.Digest),
      (Kind.root m).atByte y = digest root ∧ KeyAt m v (seq+1) x q.key ∧
      (Queries.plan OracleAddress.codec t q).map Fin.val = r.1.toFinset.sort (· ≤ ·) ∧
      OracleAddress.Chain t db (seq + (l.length - r.2.2.length)) (digest r.2.1)
        (past ++ [(y,v),(x,q.raw)]) := by
  obtain ⟨y,x,v,q,xs,check,rootEq,hv,idx,hq,cnt,raw,_,draw⟩ := replay scan sub
  obtain ⟨plan,stop⟩ := QueryFrames.query agree draw
  refine ⟨q,y,x,v,rootEq,idx,by rw [plan,raw,ordered],?_⟩
  have before := (Kind.root m).extend chain check (mem hv)
  obtain ⟨valid,order,_,rfl⟩ := idx
  have next := OracleAddress.Chain.query before q.key m valid order q.raw (mem hq)
  rw [← cnt,← stop]
  rw [List.append_assoc] at next
  exact next

end
end IndexReplay
