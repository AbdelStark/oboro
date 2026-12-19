import StreamCount
import PrefixReplay
import QueryReplay
import PublicReceiver

/-! Accounting for the four disjoint receipt tapes, plus full registration.
The rest of the oracle budget must also cover other calls and aborted work. -/
namespace ReceiptCount
open FieldStream (Block Tape)
open PanelStream (Tile Panel)
open QueryStream (Hash Paths)
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

theorem panels {d : Tile} {ps : List Panel} {events calls : Tape}
    {entries : List PrefixStream.Request} {h : Block}
    (valid : ChallengeReplay.fits events)
    (start : PanelStream.check d ps events = some (entries,h,calls)) :
    events.length = 331 + calls.length ∧ (PanelStream.inputs d ps).length = 5596 := by
  obtain ⟨init,_,_,linked⟩ := PanelStream.checked start
  obtain ⟨front,eq,len,_,count,total⟩ := PrefixReplay.checked valid init
  rw [List.map_map] at total
  change (entries.map (·.2.2)).sum = 5115 at total
  rw [eq,List.length_append,len,PanelStream.inputs,List.length_cons,StreamCount.panels d linked,
    count,total]
  exact ⟨rfl,rfl⟩

abbrev outside := 1048575 + 5596 + 69000 + 7
abbrev remainder := 2^79 - 336*outside

theorem single {registration rows events extra : Tape} {hash : Hash} {p : Paths hash}
    (base : registration.length = 1048575) (panels : rows.length = 5596)
    (transcript : events.length ≤ 2^64) (paths : p.calls.length ≤ 69000)
    (barriers : extra.length = 7) :
    (QueryStream.history rows events p ++ extra).length ≤ 2^64 + 74603 ∧
    (registration ++ QueryStream.history rows events p ++ extra).length ≤ 2^64 + outside := by
  simp only [QueryStream.history,List.length_append,outside]
  omega

theorem session {cost : Fin 336 → ℕ} {other : ℕ}
    (tiles : ∀ i, cost i ≤ 2^64 + outside) (left : other ≤ remainder) :
    other + ∑ i, cost i ≤ PublicReceiver.perSession := by
  have cap := Finset.sum_le_sum (s := Finset.univ) (fun i _ => tiles i)
  rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,smul_eq_mul] at cap
  exact le_trans (Nat.add_le_add left cap) (by decide)

theorem total {r sessions : ℕ} {cost : Fin sessions → Fin 336 → ℕ} {other : Fin sessions → ℕ}
    (adv : r ≤ 2^100) (many : sessions ≤ 2^20)
    (tiles : ∀ j i, cost j i ≤ 2^64 + outside) (left : ∀ j, other j ≤ remainder) :
    r + 2 + ∑ j, (other j + ∑ i, cost j i) ≤ HashDependencies.Calls := by
  refine le_trans (Nat.add_le_add_left (Finset.sum_le_sum (s := Finset.univ)
    (fun j _ => session (tiles j) (left j))) _) ?_
  rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,smul_eq_mul]
  exact PublicReceiver.allowance adv many

end
end ReceiptCount
