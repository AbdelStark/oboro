import PathStream
import FoldReads

/-! A successful byte walk supplies the CompactPaths plan and all its
Q44 parent records. The salt and column checks are separate. -/
namespace PathReplay
open FieldStream (put Block Tape)
open PathStream (children layer walk parent)
open ChallengeFrames (digest)
open ChallengeReplay (key log)
open WireOctets (view)
open OracleAddress (Address)
open FieldPrefix (Digest)
open JointInputs (History)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def nodes (xs : PathStream.Nodes) : Q44Paths.Nodes :=
  xs.map fun x => (x.1,digest x.2)

variable {n m : ℕ} {root : Block} {xs ys : PathStream.Nodes} {todo more : List Block}
    {l u : Tape} {db : History}

theorem address (a b : Block) :
    OracleAddress.wire (key (parent a b)) = ReachableColumns.parent (digest a) (digest b) := by
  have short : (parent a b).size < 2^64 := by
    rw [parent,ByteArray.size_append,ByteArray.size_append,FieldStream.put_size,a.property,b.property]
    decide
  have one : view (put 1 1) = true :: List.replicate 7 false := by decide +kernel
  rw [ChallengeReplay.at_key short,parent,WireOctets.append,WireOctets.append,one,
    ChallengeFrames.block,ChallengeFrames.block,List.append_assoc]
  rfl

theorem distinct {js : List ℕ} (ok : js.Nodup) : Q44Paths.dedup js = js := by
  induction js with
  | nil => rfl
  | cons i l ih =>
    obtain ⟨nm,nd⟩ := List.nodup_cons.mp ok
    have ne : l.head? ≠ some i := by
      cases l with
      | nil => simp
      | cons j ys =>
        simp only [List.head?_cons,ne_eq,Option.some.injEq]
        exact fun eq => nm (List.mem_cons.mpr (.inl eq.symm))
    rw [Q44Paths.dedup,ite_eq_right ne,ih nd]

theorem scheduled {raw : List ℕ} {js : Fin m → ℕ}
    (range : ∀ i ∈ raw, i < 2^n) (eq : List.ofFn js = FoldStream.plan raw) :
    CompactPaths.Plan n (FoldStream.plan raw) js := by
  have nd : (FoldStream.plan raw).Nodup :=
    (List.mergeSort_perm _ _).nodup_iff.mpr List.nodup_eraseDups
  refine ⟨?_,_,List.Perm.refl _,?_,?_⟩
  · intro j hj
    exact range j (by simpa [FoldStream.plan] using hj)
  · simpa only [FoldStream.plan,decide_eq_true_eq] using
      (List.pairwise_mergeSort (le := fun a b : ℕ => decide (a ≤ b))
        (by simp only [decide_eq_true_eq]; exact fun _ _ _ => le_trans)
        (by simp; exact le_total) raw.eraseDups)
  · exact eq.trans (distinct nd).symm

theorem paired {i : ℕ} {a t : Block} {c : PathStream.Children}
    (step : children i a xs todo = some c)
    (hash : Q44Paths.Hashed OracleAddress.wire db (digest c.left) (digest c.right) (digest t))
    (ok : Q44Paths.Layer OracleAddress.wire db (nodes c.rest) (c.more.map digest)
      (nodes ys) (more.map digest)) :
    Q44Paths.Layer OracleAddress.wire db (nodes ((i,a)::xs)) (todo.map digest)
      (nodes ((i/2,t)::ys)) (more.map digest) := by
  unfold children at step
  split at step
  next odd =>
    cases todo with
    | nil => contradiction
    | cons b bs =>
      have eq : 2*(i/2)+1 = i := by omega
      obtain rfl : (⟨b,a,xs,bs⟩ : PathStream.Children) = c := Option.some.inj step
      simpa only [eq,nodes,List.map_cons] using Q44Paths.Layer.right (i := i/2) hash ok
  next even =>
    have eq : 2*(i/2) = i := by omega
    split at step
    next both =>
      cases xs with
      | nil => contradiction
      | cons x tail =>
        obtain ⟨j,b⟩ := x
        obtain rfl : j = i+1 := Option.some.inj both
        obtain rfl : (⟨a,b,tail,todo⟩ : PathStream.Children) = c := Option.some.inj step
        simpa only [eq,nodes,List.map_cons] using Q44Paths.Layer.both (i := i/2) hash ok
    next missing =>
      cases todo with
      | nil => contradiction
      | cons b bs =>
        obtain rfl : (⟨a,b,xs,bs⟩ : PathStream.Children) = c := Option.some.inj step
        have miss : (nodes xs).head?.map Prod.fst ≠ some (2*(i/2)+1) := by
          rw [nodes,List.head?_map,Option.map_map,eq]
          exact missing
        simpa only [eq,nodes,List.map_cons] using Q44Paths.Layer.left (i := i/2) miss hash ok

theorem recorded (sub : log l ⊆ db) (ok : layer xs todo l = some (ys,more,u)) :
    Q44Paths.Layer OracleAddress.wire db (nodes xs) (todo.map digest) (nodes ys) (more.map digest) ∧
      log u ⊆ db := by
  induction l generalizing xs todo ys more u with
  | nil =>
    cases xs with
    | nil =>
      rw [layer] at ok
      cases ok
      exact ⟨.nil,sub⟩
    | cons => contradiction
  | cons p l ih =>
    obtain ⟨input,t⟩ := p
    cases xs with
    | nil =>
      rw [layer] at ok
      cases ok
      exact ⟨.nil,sub⟩
    | cons x xs =>
      obtain ⟨i,a⟩ := x
      obtain ⟨c,zs,bs,v,step,rfl,tail,eq⟩ := PathStream.consumed_pair ok
      cases eq
      have rest : log l ⊆ db := fun _ h => sub (List.mem_cons_of_mem _ h)
      obtain ⟨next,left⟩ := ih rest tail
      exact ⟨paired step ⟨_,sub List.mem_cons_self, address c.left c.right⟩ next,left⟩

theorem reached (sub : log l ⊆ db) (ok : walk n xs todo l = some ys) :
    Q44Paths.Walk OracleAddress.wire db n (nodes xs) (todo.map digest) (nodes ys) := by
  induction n generalizing xs todo l with
  | zero =>
    cases todo <;> cases l <;> simp only [walk,Option.some.injEq,reduceCtorEq] at ok
    cases ok
    exact .zero
  | succ n ih =>
    simp only [walk,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨zs,bs,v⟩,start,tail⟩ := ok
    obtain ⟨level,left⟩ := recorded sub start
    exact .succ level (ih left tail)

/-- The caller supplies compact decoding and the leaf records. The query
order, exact sibling walk and final digest follow from the byte check. -/
theorem accepted {src r s d : ℕ} {raw : List ℕ} {js : Fin m → ℕ} {hs : Fin m → Block}
    {restore : (Fin r → M31Tower.F) → (Fin d → M31Tower.F)}
    {bs : List Bool} {a : CompactCells.Segment s m r}
    (bytes : CompactCells.decode s m r bs = some a)
    (siblings : todo.map digest = List.ofFn a.siblings)
    (leaf : ∀ k, ∃ x : Address, (x,digest (hs k)) ∈ db ∧ OracleAddress.wire x =
      ReachableColumns.salted (ColumnCells.u32 src) (ColumnCells.u32 d)
        (ColumnCells.u64 (js k)) (a.salts k)
        (BaseColumns.pack 32 (restore (CompactCells.part a.cells k))))
    (sub : log l ⊆ db) (ok : PathStream.check n root raw
      (List.ofFn fun k => (js k,hs k)) todo l = some ()) :
    CompactPaths.Accepted db src n (digest root) (FoldStream.plan raw) js restore bs a := by
  obtain ⟨⟨_,_,_,range⟩,eq,done⟩ := PathStream.consumed ok
  rw [List.map_ofFn] at eq
  have h := reached sub done
  rw [siblings,nodes,List.map_ofFn] at h
  exact ⟨bytes,scheduled range eq,fun k => digest (hs k),_,leaf,h,rfl⟩

end
end PathReplay
