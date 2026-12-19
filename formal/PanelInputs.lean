import PanelStream
import QueryStream

/-! Materialize the panel calls and transcript through the last claim from raw inputs. -/
namespace PanelInputs
open FieldStream (put Block Tape)
open PanelStream (Tile Panel Row)
open PrefixStream (Op Request)
open QueryStream (Hash replay)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

structure Position where
  exponent : Fin (2^32)
  digits : Fin 256
  input : ByteArray

structure Packet where
  frame : ByteArray
  rows : List Position

def row (hash : Hash) (r : Position) : Row :=
  ⟨r.exponent,r.digits,r.input,hash r.input⟩

def panel (hash : Hash) (d : Tile) (i : Nat) (p : Packet) : Panel :=
  let v : Panel := ⟨hash (PanelStream.group d i),d.registry,p.frame,hash p.frame,
    p.rows.map (row hash)⟩
  {v with context := hash (PanelStream.context d v)}

def panels (hash : Hash) (d : Tile) : Nat → List Packet → List Panel
  | _, [] => []
  | i, p::ps => panel hash d i p :: panels hash d (i+1) ps

def pairs : Nat → List Panel → List (Op × ByteArray)
  | _, [] => []
  | i, p::ps =>
    let next := (Op.context,p.context.val) :: (.claims,p.claims.val) :: pairs (i+1) ps
    if i%32 = 0 then (.cohorts,ByteArray.empty) :: next else next

def schedule (d : Tile) (ps : List Panel) : List (Op × ByteArray) :=
  [(.header,ByteArray.empty),(.arithmetic,ByteArray.empty),(.root,d.root.val),
    (.norms,d.norms.val),(.replies,ByteArray.empty)] ++ pairs 0 ps

def chain (hash : Hash) : Block → Nat → List (Op × ByteArray) → Tape
  | _, _, [] => []
  | h, n, (op,v)::xs =>
    let msg := IndexStream.event h (n+1) op.tag.toUTF8 op.label.toUTF8 (op.expected.getD v)
    let y := hash msg
    (msg,y) :: chain hash y (n+1) xs

def header (hash : Hash) (d : Tile) (ps : List Panel) : Tape :=
  let h := hash PrefixStream.initial
  (PrefixStream.initial,h) :: chain hash h 0 (schedule d ps)

def answers (hash : Hash) (t : Tape) := ∀ e ∈ t, e.2 = hash e.1

theorem chained (hash : Hash) (h : Block) (n : Nat) (xs : List (Op × ByteArray)) :
    answers hash (chain hash h n xs) := by
  induction xs generalizing h n with
  | nil => simp [answers,chain]
  | cons op xs ih =>
    obtain ⟨op,v⟩ := op
    rw [chain]
    intro e mem
    rcases List.mem_cons.mp mem with rfl|tail
    · rfl
    · exact ih _ _ _ tail

theorem messages (hash : Hash) (d : Tile) (i : Nat) (p : Packet) :
    answers hash (PanelStream.messages d i (panel hash d i p)) := by
  intro e mem
  rw [PanelStream.messages] at mem
  simp only [List.mem_cons] at mem
  rcases mem with rfl|rfl|rfl|mem
  · rfl
  · rfl
  · rfl
  · obtain ⟨r,inRows,rfl⟩ := List.mem_map.mp mem
    change r ∈ p.rows.map (row hash) at inRows
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp inRows
    rfl

theorem calls (hash : Hash) (d : Tile) (i : Nat) (ps : List Packet) :
    answers hash (PanelStream.calls d i (panels hash d i ps)) := by
  induction ps generalizing i with
  | nil => simp [answers,panels,PanelStream.calls]
  | cons p ps ih =>
    rw [panels,PanelStream.calls]
    intro e mem
    rcases List.mem_append.mp mem with left|right
    · exact messages hash d i p e left
    · exact ih _ e right

def room (t : Tape) := t.all fun e => decide (e.1.size < 2^64)

theorem generated {hash : Hash} {d : Tile} {parts : List Packet} {tail : Tape}
    (anchor : d.anchor = hash (PanelStream.descriptor d))
    (ok : room (PanelStream.inputs d (panels hash d 0 parts) ++
      header hash d (panels hash d 0 parts)) = true)
    (last : replay hash tail = true) :
    replay hash (PanelStream.inputs d (panels hash d 0 parts) ++
      (header hash d (panels hash d 0 parts) ++ tail)) = true := by
  rw [← List.append_assoc,QueryStream.appended,last,Bool.and_true,QueryStream.played]
  intro e mem
  refine ⟨of_decide_eq_true (List.all_eq_true.mp ok e mem),?_⟩
  rcases List.mem_append.mp mem with left|right
  · rcases List.mem_cons.mp left with rfl|seen
    · exact anchor
    · exact calls hash d 0 parts e seen
  · rcases List.mem_cons.mp right with rfl|seen
    · rfl
    · exact chained hash _ 0 _ e seen

end
end PanelInputs
