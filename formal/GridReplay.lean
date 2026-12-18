import GridBytes
import PanelDirectory

/-! Connect the executable descriptor check to the authenticated row bits
and the minimal grid used by the receiver. -/
namespace GridReplay
open WireOctets (view)
open ChallengeReplay (key)
open PanelStream (Row Panel)
open GridBytes
open Bf16Grid (Word)
noncomputable section
set_option maxHeartbeats 790000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

theorem padded (m n : Nat) :
    pad m n = Nat.findGreatest (fun j => 2^j ∣ m) n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [pad,Nat.findGreatest_succ,ih]

theorem low (m : Nat) : firstBit m = GridScan.lo m := by
  rw [firstBit,padded]
  rfl

theorem high (m : Nat) : lastBit m = GridScan.hi m := by
  rw [lastBit,Nat.log2_eq_log_two]
  rfl

theorem same (xs : List Word) : scan xs = GridScan.scan xs := by
  simp only [scan,GridScan.scan,GridScan.passes,GridScan.floorBit,GridScan.refineAt,low,high]
  rfl

theorem row {k : ℕ} {b : ByteArray} (size : b.size = 2*k) :
    view b = JointFields.rowBits (words k b) := by
  have bits : view b = List.ofFn fun j : Fin (k*16) => BitWindow.bit b j.val := by
    refine List.ext_getElem (by rw [WireOctets.size,List.length_ofFn,size]; omega) ?_
    intro j h _
    rw [WireOctets.get h,List.getElem_ofFn]
  rw [bits,List.ofFn_mul,JointFields.rowBits,window,List.map_ofFn]
  refine congrArg List.flatten (congrArg List.ofFn ?_)
  funext i
  refine congrArg List.ofFn ?_
  funext j
  have rd := BitWindow.little_reads (b := b) (n := 2) (2*i.val) (by omega)
  change BitWindow.bit b (i.val * 16 + j.val) =
    (BitWindow.little b (2*i.val) 2 % 65536).testBit j.val
  have f : BitWindow.little b (2*i.val) 2 < 65536 := rd.fits
  rw [Nat.mod_eq_of_lt f,rd.atBit j.val (by omega),show 8*(2*i.val) = i.val*16 by omega]

theorem address {b : ByteArray} (size : b.size < 2^64) : (key b).val = view b := by
  have room : (view b).length < 2^128 := by rw [WireOctets.size]; omega
  rw [key,dite_eq_left room]

theorem aligned {k : ℕ} {r : Row} (ok : check k r = true) :
    (key r.input).val = JointFields.rowBits (words k r.input) ∧
    ScannedRows.aligned (PanelMessages.grid r) (words k r.input) := by
  obtain ⟨len,room,g,seen,cap,exp⟩ := decoded (checked k r ok)
  rw [same] at seen
  exact ⟨(address room).trans (row len),g,r.digits.val,seen,cap,exp,rfl⟩

theorem finite {k : ℕ} {r : Row} (ok : check k r = true) :
    ∀ x ∈ words k r.input, Bf16Grid.exponent x ≠ 255 := by
  obtain ⟨_,g,d,seen,_⟩ := aligned ok
  exact (GridScan.accepted.mp (Option.isSome_iff_exists.mpr ⟨(g,d),seen⟩)).2

open PackingWire (Cursor)
open MemberScan (buckets)
open ReceiverPosition (Record codes)
open FrozenDecoder (Source)
open PanelMessages (bytes anchor context grid)
open CanonicalPanels (Recorded)
open JointInputs (History Request)
open GroupVisits (Visits unpack)

/-- Walk the actual rows and check their descriptors immediately before
the corresponding rank and mask reads. No second list of words is supplied. -/
inductive Rows (s : Source) : List Row → Cursor → List Record → Cursor → Prop where
  | stop {c} : Rows s [] c [] c
  | more {x xs c u d t r rs} (checked : check s.k x = true)
      (native : VisitorFolds.Native r)
      (data : unpack s.rows 1 c u r.ranks)
      (bounded : ∀ k ∈ (codes r).toList, k < s.rows)
      (visits : Visits (buckets (codes r)) (s.digits+x.digits.val-1) 0 none [] u r.visits d)
      (later : Rows s xs d rs t) : Rows s (x::xs) c (r::rs) t

variable {s : Source} {d : PanelStream.Tile} {p : Panel} {db : History} {req : Request}
    {item : Recorded s (anchor d) db req (bytes d p)}
    {rs : List Record} {xs : List Row} {c t : Cursor}

theorem calls (trace : Rows s xs c rs t) (whereAt : item.context = context d p)
    (prior : List Row) (all : p.rows = prior ++ xs) :
    ReceiverPanel.Calls item prior.length c rs t := by
  have count : req.count = p.rows.length := by
    rw [item.count,whereAt,context,List.length_map]
  induction trace generalizing prior with
  | stop =>
    rw [all,List.append_nil] at count
    rw [← count]
    exact .stop
  | @more x xs c u j t r rs checked native data bounded visits _ ih =>
    have live : prior.length < req.count := by simp [count,all]
    have atRow : p.rows[prior.length]? = some x := by simp [all]
    have tail := ih (prior ++ [x]) (by simp [all])
    rw [List.length_append,List.length_singleton] at tail
    obtain ⟨encoded,agrees⟩ := aligned checked
    refine .more (xs := words s.k x.input) (addr := key x.input) (f := grid x)
      live ?_ ?_ (length _ _) encoded agrees native data bounded visits tail
    · simp [whereAt,context,atRow]
    · simp [bytes,atRow]

structure Frame (s : Source) (p : Panel) (rs : List Record) : Prop where
  length : 0 < p.rows.length ∧ p.rows.length ≤ 32
  header : ReceiverFrame.Header p.frame
  body : ∃ t, Rows s p.rows ⟨p.frame,128⟩ rs t ∧ t.offset = 8*p.frame.size

theorem accepted (shape : 0 < s.rows ∧ s.rows ≤ 8192) (digits : s.digits ≤ 8)
    (trace : Frame s p rs) (whereAt : item.context = context d p) :
    ReceiverPanel.Accepted item rs := by
  have count : req.count = p.rows.length := by
    rw [item.count,whereAt,context,List.length_map]
  have room : p.frame.size < 2^64 := by have := trace.header.budget; omega
  have eq : (bytes d p).frame.val = view p.frame := address room
  have recover := WireOctets.recover eq room
  refine ⟨shape,digits,count.symm ▸ trace.length,?_,?_,?_⟩
  · rw [eq,WireOctets.size]
    omega
  · rw [recover]
    exact trace.header
  · obtain ⟨t,walk,last⟩ := trace.body
    rw [recover]
    exact ⟨t,calls walk whereAt [] rfl,last⟩

/-- Preserve the received frame order and every individual cursor extent. -/
theorem directory {ps : List Panel} {frames : List (List Record)}
    {es : List PrefixStream.Request} (d : PanelStream.Tile) (db : History)
    (shape : 0 < s.rows ∧ s.rows ≤ 8192) (digits : s.digits ≤ 8)
    (parsed : List.Forall₂ (Frame s) ps frames)
    (linked : PanelStream.links es ps = true) :
    PanelDirectory.Reads d s db es ps frames.flatten := by
  induction parsed generalizing es with
  | nil =>
    cases es with
    | nil => exact .stop
    | cons => contradiction
  | cons h _ ih =>
    cases es with
    | nil => contradiction
    | cons e es =>
      simp only [PanelStream.links,Bool.and_eq_true] at linked
      exact .next (fun _ same => accepted shape digits h same) (ih linked.2)


end
end GridReplay
