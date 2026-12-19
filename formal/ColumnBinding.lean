import ColumnIssue
import ParcelInputs

/-! The restored words sent for arithmetic are exactly the cells
selected by the semantic reader at each authenticated index. -/
namespace ColumnBinding
open M31Tower (F)
open FieldStream (Block)
open JointInputs (History)
open QueryStream (Hash)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open FoldStream (plan)
open IndexStream (width)
open CellReplay (layout)
open WireOctets (view)
open CompactPaths (Accepted lookup)
noncomputable section
set_option maxHeartbeats 1400000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {h src : ℕ} {a : BaseColumns.Shape h} {k : Fin 4} {xs : List ℕ}
    {old : Block} {buf out : ByteArray} {db : History} {hash : Hash}

abbrev Batch (xs : List ℕ) := ParcelStream.Parcel (plan xs).length

def index (p : Batch xs) (i : Fin (plan xs).length) := (p.cols i).index

def entries (a : BaseColumns.Shape h) (p : Batch xs) :=
  CellReplay.data p.todo p.cols (a.digits*a.occupied) p.payload

def row (a : BaseColumns.Shape h) (p : Batch xs) (i : Fin (plan xs).length) :=
  a.cell (lookup (index p) (entries a p).cells (index p i))

structure Checked (db : History) (a : BaseColumns.Shape h) (src : ℕ) (k : Fin 4)
    (xs : List ℕ) (old : Block) (buf out : ByteArray) (p : Batch xs) (words : Array ℕ) : Prop where
  sent : out = ColumnPacket.emit (layout a) p words
  unpacked : CellStream.unpack ((plan xs).length*(layout a).sent) p.payload = some words
  accepted : Accepted db (src+k.val) (width k) (digest old) (plan xs) (index p)
    a.cell (view (buf.extract 0 (ParcelStream.span (layout a) (width k) xs))) (entries a p)

variable {p : Batch xs} {words : Array ℕ}

theorem restored (ok : Checked db a src k xs old buf out p words)
    (i : Fin (plan xs).length) (j : a.Physical) :
    (layout a).restore words i.val j.val = (row a p i j).val := by
  rw [row,CompactPaths.at_slot ok.accepted.order]
  exact CellReplay.restore a ok.unpacked i j

theorem packed (ok : Checked db a src k xs old buf out p words)
    (i : Fin (plan xs).length) :
    view (CellStream.body (layout a) words i.val) = BaseColumns.pack 32 (row a p i) :=
  CellReplay.body (s := layout a) (restored ok i)

theorem ordered (ok : Checked db a src k xs old buf out p words) :
    index p = (plan xs).get :=
  ParcelInputs.order (e := ⟨xs,[],[]⟩) (k := k) ok.accepted.order

theorem bound (ok : ColumnPacket.read hash (layout a) src k xs old buf = some out)
    (seen : ∀ level rest, QueryStream.part hash (layout a) src k xs buf = some (level,rest) →
      log level.path.1 ⊆ db ∧ log level.path.2 ⊆ db) :
    ∃ p words, Checked db a src k xs old buf out p words := by
  obtain ⟨level,rest,p,words,part,check,unpack,_,_,_,sent⟩ := ColumnPacket.checked ok
  obtain ⟨left,right⟩ := seen level rest part
  obtain ⟨same,_,done⟩ := ParcelReplay.recovered check
  have auth := CellReplay.accepted a left right done
  rw [same] at auth
  exact ⟨p,words,sent,unpack,auth⟩

end
end ColumnBinding
