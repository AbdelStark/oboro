import RootTree
import CellReplay
import WeightBasis

/-! The registrar hashes the whole physical column. The receiver can
derive its base-column authentication premise from that registration. -/
namespace RootReplay
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key log)
open JointInputs (History)
open M31Tower (F)
open RootStream (full input build)
open QueryStream (Hash)
open CellReplay (layout)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {h n src : ℕ} {a : BaseColumns.Shape h} {db : History}
    {root : Block} {hash : Hash} {salt : ℕ → Block} {v : ℕ → a.Physical → F}

def values (y : a.Physical → F) := Array.ofFn fun i => (y i).val

theorem restored (y : a.Physical → F) (i : a.Physical) :
    (full (layout a)).restore (values y) 0 i.val = (y i).val := by
  have pos : 0 < 2^h := Nat.two_pow_pos _
  have lt : i.val/2^h < a.height := (Nat.div_lt_iff_lt_mul pos).mpr i.isLt
  have eq : i.val/2^h * 2^h + i.val%2^h = i.val := Nat.div_add_mod' _ _
  simp [CellStream.Shape.restore,full,layout,lt,Nat.mod_lt _ pos,eq,values,i.isLt]

def message (a : BaseColumns.Shape h) (src : ℕ) (salt : ℕ → Block)
    (v : ℕ → a.Physical → F) (j : ℕ) :=
  input (layout a) src j (salt j) (values (v j))

theorem authenticated (depth : h ≤ 18)
    (bound : (build hash n (message a src salt v)).1 = [root])
    (seen : log (build hash n (message a src salt v)).2 ⊆ db) :
    (build hash n (message a src salt v)).2.length + 1 = 2*2^n ∧
    BaseColumns.Bundle db src n (digest root) v (List.range (2^n)) := by
  obtain ⟨len,ys,all,order,small,found,walk⟩ := RootTree.linked bound seen
  refine ⟨len,ys,[(0,digest root)],[],all,order,small,?_,walk,rfl⟩
  intro i t member
  exact ⟨_,digest (salt i),found i t member,
    CellReplay.address (s := full (layout a)) (k := 0) depth a.depth (restored (v i))⟩

open ModelImage (Image)
open WeightRows (Files)
open FrozenDecoder (Reading table)
open CausalEvaluation (Coordinates)
open WeightBasis (sources placed symbols Complete)
open OpeningReplay (Width)

variable {x : Image} {files : Files} {i : Fin 336}
    {rows : List Reading}

def registration (hash : Hash) (src : ℕ) (salt : ℕ → Block)
    (b : Coordinates (table (sources x files i) rows))
    (shape : BaseColumns.Shape b.hi.length) :=
  build hash (Width 0) (message shape src salt (symbols b shape))

theorem coverage
    (b : Coordinates (table (sources x files i) rows))
    (shape : BaseColumns.Shape b.hi.length)
    (registered : (registration hash src salt b shape).1 = [root])
    (seen : log (registration hash src salt b shape).2 ⊆ db) :
    (registration hash src salt b shape).2.length = 1048575 ∧
    Complete db src (digest root) b shape := by
  have depth : b.hi.length ≤ 18 := by
    rw [(RegistryReplay.lengths b).2,((placed x files).shape i).top]
    unfold TileMap.high TileMap.rowBits
    split_ifs <;> omega
  obtain ⟨len,full⟩ := authenticated depth registered seen
  exact ⟨Nat.succ.inj len,full⟩

end
end RootReplay
