import GridScan
import PositionOrder

/-! Derive the eight-plane reader checks from an ordered row
and the receiver's scan of its BF16 words. -/
namespace ScannedRows
open GridScan (scan)
open Bf16Grid (Word)
open FrozenDecoder (Reading Source)
open PlaneBounds (digit)
open JointInputs (Grid Bytes History Request)
open CanonicalPanels (Recorded Anchor)
noncomputable section

set_option maxHeartbeats 650000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {xs : List Word} {s : Source} {r : Reading} {tile : Fin 336}
    {g d : ℕ} {a : Anchor} {tape : History} {req : Request} {b : Bytes}

def exponentBits (g : ℕ) := (g+(2^32-133)) % 2^32

theorem decoded (h : g ≤ 260) : (exponentBits g+133)%2^32 = g := by
  unfold exponentBits
  omega

/-- Attested descriptor values are those obtained by rescanning
the row, with the exponent serialized as a signed u32 pattern. -/
def aligned (f : Grid) (xs : List Word) :=
  ∃ g d, scan xs = some (g,d) ∧ d ≤ 8 ∧
    f.exponent.val = exponentBits g ∧ f.digits.val = d

theorem split (data : r.input.val = JointFields.rowBits xs)
    (read : scan xs = some (r.grid,r.digits)) (cap : r.digits ≤ 8) (i : Fin xs.length) :
    ∃ p q, Bf16Grid.decode (xs.get i) r.grid (GridScan.trailing (GridScan.mag (xs.get i))) = some p ∧
      FrozenDecoder.split r i.val = some q ∧ digit p = digit q ∧
      ∀ a : Fin 8, r.digits ≤ a.val → digit q a = 0 := by
  rw [FrozenDecoder.split,JointFields.input xs data i]
  exact GridScan.planes read cap (xs.get_mem i)

theorem ready (data : r.input.val = JointFields.rowBits xs) (size : xs.length = s.k)
    (read : scan xs = some (r.grid,r.digits)) (cap : r.digits ≤ 8) :
    FrozenDecoder.ready s r := by
  have good := GridScan.valid read
  refine ⟨by rw [data,JointFields.rowSize,size],good.start,good.width.1,cap,?_⟩
  intro j hj
  obtain ⟨p,q,_,got,_,_⟩ := split data read cap ⟨j,by omega⟩
  exact Option.isSome_iff_exists.mpr ⟨q,got⟩

theorem support (data : r.input.val = JointFields.rowBits xs) (size : xs.length = s.k)
    (read : scan xs = some (r.grid,r.digits)) (cap : r.digits ≤ 8)
    (j : RowBindings.Index s.width) (a : Fin 8) (after : r.digits ≤ a.val) :
    PlaneBounds.planes (FrozenDecoder.pair s r) a j = 0 := by
  rw [PlaneBounds.planes,FrozenDecoder.pair]
  split
  · next live =>
    obtain ⟨p,q,_,got,_,empty⟩ := split data read cap ⟨j.val,by omega⟩
    rw [got,Option.getD_some]
    exact empty a after
  · simp [FrozenDecoder.blank,digit]

theorem fromContext (item : Recorded s a tape req b) (small : req.count ≤ 32)
    (i : Fin req.count) (claim : PackingWire.Position)
    {f : Grid} {addr : OracleAddress.Address}
    (loc : item.context.rows[i.val]? = some f) (row : b.rows[i.val]? = some addr)
    (size : xs.length = s.k) (data : addr.val = JointFields.rowBits xs)
    (checked : aligned f xs) :
    ∃ r, FrozenDecoder.read b i.val claim = some r ∧ r.packed = claim ∧ r.input = addr ∧
      (addr,f.input) ∈ tape ∧ FrozenDecoder.ready s r ∧
      scan xs = some (r.grid,r.digits) ∧
      ∀ j (a : Fin 8), r.digits ≤ a.val → PlaneBounds.planes (FrozenDecoder.pair s r) a j = 0 := by
  obtain ⟨g,d,read,cap,exp,len⟩ := checked
  obtain ⟨addr',f',x,y,pin,parsed⟩ := JointFields.decoded item small i claim
  have aeq := Option.some.inj (x.symm.trans row)
  have feq := Option.some.inj (y.symm.trans loc)
  subst addr' f'
  rw [exp,decoded (GridScan.valid read).start,len] at parsed
  let r : Reading := ⟨addr,g,d,claim⟩
  exact ⟨r,parsed,rfl,rfl,pin,ready (r := r) data size read cap,read,
    support (r := r) data size read cap⟩

end
end ScannedRows
