import BarrierChain

/-! Compare the native full and reduced column weight paths.
The full path fixes the four row bits by adjacent pair folds. -/
namespace StateWeights
open M31Tower (F E16)
open CircleSpace (Coeff)
open CircleGenerator (firstFold reduce)
open OpeningReplay (State Width points)
open BarrierChain (Stage advance)
open BarrierLevel (state folded)
open SuffixWire (Step)
open ParcelWork (Inputs)
open OracleAddress (Address)
open HashDependencies (Digest)
open JointInputs (History)
open PublicCircle (embed)
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {K : Type} [Field K] {T : Type} [Fintype T] {n : ℕ}

def four (w : ℕ) (z : Fin 4 → K) (v : Coeff K (w+4)) : Coeff K w :=
  firstFold w (z 3) [] (firstFold w (z 2) [z 3]
    (firstFold w (z 1) [z 2,z 3] (firstFold w (z 0) [z 1,z 2,z 3] v)))

theorem paired (w : ℕ) (z : Fin 4 → K) (v : Coeff K (w+4)) :
    four w z v = reduce w (points z) v := by
  unfold points
  rw [CircleGenerator.reduce_step,CircleGenerator.reduce_step,
    CircleGenerator.reduce_step,CircleGenerator.reduce_step,CircleGenerator.finish]
  rfl

def full (ι : F →+* K) (d : ℕ) (z : Fin 4 → K) (v : Coeff K (d+1+4))
    (pick : T → RowBindings.Index n) (β : T → K) :=
  four (d+1) z (v + CircleTranspose.output ι (d+1+4) pick β)

theorem agree (ι : F →+* K) (d : ℕ) (z : Fin 4 → K) (v : Coeff K (d+1+4))
    (pick : T → RowBindings.Index n) (β : T → K) (small : n ≤ 30) (width : d+1+4 ≤ n) :
    full ι d z v pick β = RowBindings.update ι d (points z) v pick β := by
  rw [full,paired]
  exact CircleTranspose.reduced_weights ι d (points z) small width v pick β

variable {db : History} {src start size : ℕ} {j : Fin 3} {p : SuffixWire.Plan}
    {r : Digest} {st : State Address E16 j.castSucc (size+1+4)} {v : Step p}
    {rows : List E16} {s : FoldStream.Step} {hash : QueryStream.Hash}
    {x : Inputs db src (j := j.castSucc) r st.src (p := p) v.2.1}

theorem domain (i : Fin 3) : Width i.castSucc ≤ 30 := by
  revert i
  decide

theorem fits (i : Fin 3) : (13-4*i.val)+1+4 ≤ Width i.castSucc := by
  revert i
  decide

theorem next (u : Stage hash start j st v x rows s)
    (width : size+1+4 ≤ Width j.castSucc) :
    full embed size u.zs st.weights x.1.get u.β = (advance u).weights := by
  have eq := agree embed size u.zs st.weights x.1.get u.β (domain j) width
  unfold advance LinkedSuffix.advance
  with_reducible exact eq

theorem stored (u : Stage hash start j st v x rows s)
    (width : size+1+4 ≤ Width j.castSucc) :
    state (folded u.zs) (List.ofFn (full embed size u.zs st.weights x.1.get u.β)) u.value =
      state (folded u.zs) (List.ofFn (advance u).weights) (advance u).value := by
  rw [next u width]
  rfl

end
end StateWeights
