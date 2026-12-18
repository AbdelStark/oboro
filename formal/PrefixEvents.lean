import PrefixStream
import IndexEvents
import JointPrefix

/-! Framing of the initialization and all fixed prefix operations. -/
namespace PrefixEvents
open PrefixStream (Op Item accepts)
open WireOctets (view)
open FieldStream (Block)
open ChallengeFrames (digest)
open ChallengeReplay (key)
open TranscriptHistory (Valid)
open JointPrefix (ascii One)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

theorem initial : key PrefixStream.initial = OracleAddress.initial := by
  apply Subtype.ext
  exact (ChallengeReplay.at_key (b := PrefixStream.initial) (by decide +kernel)).trans
    (show view PrefixStream.initial = OracleAddress.initial.val by decide +kernel)

def expected (op : Op) := op.expected.map view

def item : Item → JointPrefix.Item
  | .single op => .single op.tag op.label (expected op)
  | .pair count => .pair count

theorem schedule : PrefixStream.schedule.map item = JointPrefix.schedule := by
  have rep : PrefixStream.reply.map item = JointPrefix.reply := by
    simp only [PrefixStream.reply,JointPrefix.reply,List.map_cons,List.map_append,
      List.map_replicate,List.map_nil,item]
    rw [show expected .cohorts = some (TranscriptHistory.u64 32) by decide +kernel]
    rfl
  rw [PrefixStream.schedule,JointPrefix.schedule,List.map_append,List.map_flatten,
    List.map_replicate,rep]
  simp only [List.map_cons,List.map_nil,item]
  rw [show expected .header =
    some (ascii "OBRO" ++ ExpansionMasks.octets [1,2,2,0] ++ TranscriptHistory.u64 0) by decide +kernel,
    show expected .arithmetic = some (ExpansionMasks.byte 4) by decide +kernel,
    show expected .replies = some (TranscriptHistory.u64 5) by decide +kernel]
  rfl

theorem labels (op : Op) :
    view op.tag.toUTF8 = ascii op.tag ∧ view op.label.toUTF8 = ascii op.label ∧
    Valid (ascii op.tag) ∧ Valid (ascii op.label) ∧
    ascii op.tag ≠ ascii "indices" ∧ ascii op.tag ≠ ascii "pcs-queries" ∧
    (op.expected.getD ByteArray.empty).size < 2^64 := by
  cases op <;> unfold Valid <;> decide +kernel

theorem payload (op : Op) (b : ByteArray) (h : Block)
    (size : op.expected.isSome ∨ b.size = 64) :
    ∃ v : FieldPrefix.Digest, view (op.expected.getD b) = (expected op).getD (List.ofFn v) ∧
      Valid ((expected op).getD (List.ofFn v)) := by
  unfold expected
  cases eq : op.expected with
  | none =>
    have len : b.size = 64 := by simpa [eq] using size
    refine ⟨digest ⟨b,len⟩,ChallengeFrames.block ⟨b,len⟩,?_⟩
    change Valid (List.ofFn _)
    simp only [Valid,List.length_ofFn]
    decide
  | some v =>
    have small := (labels op).2.2.2.2.2.2
    rw [eq] at small
    exact ⟨digest h,rfl,WireOctets.valid _ small⟩

theorem one {op : Op} {h : Block} {n : ℕ} {x : ByteArray}
    (room : x.size < 2^64) (ok : accepts op h n x = true) :
    One (digest h) n op.tag op.label (expected op) (key x) := by
  unfold accepts at ok
  obtain ⟨count,size,eq⟩ := of_decide_eq_true ok
  obtain ⟨v,input,valid⟩ := payload op _ h size
  obtain ⟨tag,name,t,s,ordinary,seed,_⟩ := labels op
  refine ⟨v,⟨count,t,s,valid⟩,ordinary,seed,?_⟩
  have addr : (key x).val = view x := ChallengeReplay.at_key room
  rw [addr,eq,IndexEvents.frame,tag,name,input]

end
end PrefixEvents
