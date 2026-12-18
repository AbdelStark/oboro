import FoldStream
import ProductEvents
import IndexReplay
import LinkedSuffix

/-! The same barrier whose payload is bound to the receiver supplies the
first address for the byte query reader and its ascending column plan. -/
namespace FoldReads
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (fits log)
open JointInputs (History)
open PcsFrames (Kind KeyAt)
open OpeningReplay (Queries Width)
open QueryFrames (Draw)
open RowBindings (Index)
open OracleAddress (Address)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {l t : Tape} {db : History} {m : Fin 4} {h last root : Block} {n i : ℕ}

theorem ordered (xs : List ℕ) : FoldStream.plan xs = xs.toFinset.sort (· ≤ ·) := by
  have eq : (FoldStream.plan xs).toFinset = xs.toFinset := by
    ext x
    simp [FoldStream.plan]
  have no : (FoldStream.plan xs).Nodup :=
    (List.mergeSort_perm _ _).nodup_iff.mpr List.nodup_eraseDups
  rw [← eq,eq_comm,List.toFinset_sort _ no]
  simpa only [FoldStream.plan,decide_eq_true_eq] using
    (List.pairwise_mergeSort (le := fun a b : ℕ => decide (a ≤ b))
      (by simp only [decide_eq_true_eq]; exact fun _ _ _ => le_trans)
      (by simp; exact le_total) xs.eraseDups)

theorem left (r : fits l) (sub : log l ⊆ db) (tail : t <:+ l) :
    fits t ∧ log t ⊆ db := by
  obtain ⟨front,rfl⟩ := tail
  refine ⟨fun x hx => r x (List.mem_append_right _ hx),fun x hx => sub ?_⟩
  rw [log,List.map_append]
  exact List.mem_append_right _ hx

theorem queried {xs : List (Index (Width m))} {bytes : List Bool} {z : Address}
    (room : fits l) (sub : log l ⊆ db) (pre : z.val = bytes) (hashed : (z,digest root) ∈ db)
    (ok : FoldStream.read m root h n l = some (xs.map Fin.val,last,i,t)) :
    fits t ∧ log t ⊆ db ∧ l.length+n = i+t.length ∧
    ∃ (q : Queries m) (x : Address) (v : HashDependencies.Digest),
      LinkedSuffix.Bound (Kind.root m) db (digest h) n bytes z v ∧
      KeyAt m v (n+1) x q.key ∧ (x,q.raw) ∈ db ∧
      Draw db q xs (digest last) ∧ PcsFrames.count q = i := by
  simp only [FoldStream.read,bind,Option.bind_eq_some_iff,pure,Option.some.injEq,Prod.mk.injEq] at ok
  obtain ⟨⟨raw,b,s⟩,scan,plans,rfl,rfl,rfl⟩ := ok
  obtain ⟨y,x,v,q,rs,check,bound,seen,atSeed,asked,cnt,raws,_,draw⟩ := IndexReplay.replay scan sub
  obtain ⟨_,len,rest⟩ := IndexStream.consumed scan
  dsimp only at rest
  have suf := left room sub (show s <:+ l from rest ▸ List.drop_suffix (IndexStream.whole m+3) l)
  have exactPlan : (rs.toFinset.sort (· ≤ ·)) = xs := by
    apply List.map_injective_iff.mpr Fin.val_injective
    rw [IndexReplay.ordered,← raws,← ordered]
    exact plans
  rw [exactPlan] at draw
  obtain ⟨valid,msg⟩ := (Kind.exact (Kind.root m) (digest h) n (digest root) y).mp ⟨check,bound⟩
  dsimp only at cnt len ⊢
  exact ⟨suf.1,suf.2,by omega,q,x,v,⟨pre,digest root,y,hashed,valid,msg,seen⟩,
    atSeed,asked,draw,by omega⟩

theorem symbols {bytes : List Bool} {z : Address} (room : fits l) (sub : log l ⊆ db)
    (pre : z.val = bytes) (hashed : (z,digest root) ∈ db)
    (ok : ProductStream.absorb "pcs-interlevel-symbols".toUTF8 ByteArray.empty root.val h n l =
      some (last,i,t)) :
    fits t ∧ log t ⊆ db ∧ l.length = 1+t.length ∧ i = n+1 ∧
      LinkedSuffix.Bound Kind.symbols db (digest h) n bytes z (digest last) := by
  obtain ⟨step,rfl,good,len,y,e,eq⟩ := ProductEvents.absorbed room ok
  rw [ProductStream.data,IndexEvents.frame,ChallengeFrames.block,
    show WireOctets.view "pcs-interlevel-symbols".toUTF8 = Kind.symbols.tag by decide +kernel] at eq
  rw [e] at sub
  exact ⟨good,fun _ a => sub (List.mem_cons_of_mem _ a),len,rfl,
    ⟨pre,digest root,y,hashed,step,eq,sub List.mem_cons_self⟩⟩

end
end FoldReads
