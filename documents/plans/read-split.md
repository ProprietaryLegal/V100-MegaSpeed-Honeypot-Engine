# Sharing expert reads with the processor

Use the processor for the least-used missing experts while each card
fetches the others and computes its resident gates. Keep all six picks
for the keeper. Charge whole experts, with a 64-row limit and ties by ID.

1. Check the order of launches on both boards and the split against
   exhaustive cuts of captured routes. Spoil masks, prices and contributions.
2. Time the link in warm-up, alone and together. Use the four worker
   times and the slowest of four simultaneous transfers on every rank.
3. Post before the resident gates, omit those routes in both products,
   then add the answer once.
4. Compare the other routes byte for byte. Check the sums on the test
   card before serving real prompts and replies on two boards.

## Two or three pieces on the first board

The bank receives weights during this layer's attention. Once every
piece has routes, ignore both resident experts and experts with bank
slots. Price the remaining jobs by their actual row counts. The
processor takes those with the fewest rows until another job would
cost as much time as leaving it on the link. All ranks use the same
four prices, slowest measured link and expert IDs to break ties.

Cap selected visits at 4,092. Send each participating row once in
prompt order and keep its offset. After the send, the bank fetches
the unselected misses beside the resident gates. Count every visit
for the keeper. The first rank adds each slice to its shared expert
once. A writer may use the mailbox between layers. Groups of four
pieces or more keep the full transfer schedule.

## Earlier comparison using two alternating banks

The next layer starts receiving weights before its routes are known.
Leave the coldest missing experts out. Rank them by keeper history,
breaking ties by the public fit order. Estimate the cost of a rank
from that rank's actual visits in the current layer. Charge one copy
for a job over 64 rows. Stop when adding another job would put the
processor and attention past the remaining copies.

The attention and routing allowance is an **ESTIMATE** of 19 ms per
8,000 rows. From 35 ms of work subtract two 8 ms products. Both the
link and the four processor prices come from the board at startup.
At layer zero the routes are known before the first copy, so use
the single-piece calculation across all rows.

After routing, fetch any oversized job on demand. Use the same
mailbox and keeper rules as above.
