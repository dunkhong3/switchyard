# 0056. Recognizing a role by what stays the same

Date: 2027-01-02. Status: accepted.

## Context
The router keeps a record for each role, which is one kind of work of an app, and learns for each by itself which models are good enough (ADR 0044). Until `v1.2.1` a role was a hash of the whole system prompt, in which only digits could change, and of the names of its tools. Many prompts hold something that changes with every session, though, such as a customer's name, a written date or a text that the app looked up, and each of these was a new role.

The router had nothing on such a role but what its models had done on the app's other roles, so a cheap model that did the easy ones well kept getting the hard one. A review of commit `a7ca3b5` found this and measured it.

We put such prompts into `switchyard bench cold-start`, which plays the real router without calling a model, and reproduced it before we changed anything. Of 600 sessions, in the mean of 200 draws, 13 fail when a role's prompt is always the same, 67 with a customer's name in it, 54 with a written date and 67 with looked-up text (`docs/results/cold-start/summary.json`).

## Decision
An app can name the role of a request in the `x-switchyard-role` header, and then only that name counts. Otherwise the gateway recognizes the role by what stays the same in the system prompts that the app sends with one set of tools, in the `Recognizer` class (`src/switchyard/routing/recognize.py`, lines 188–378).

It compares prompts by their runs, which are all the stretches of three words in a row, with any number as the same word as any other. A prompt holds a text when it has at least 80% of its runs and lacks nowhere more than five words in a row, which is room for a name or a date, but not for a sentence that says what another role does.

A prompt that came before keeps its role, so one that never changes keeps the name that it always had, and a ledger of an older version keeps its labels. Two prompts that hold each other are one role, which keeps only the runs that both have, so the name of a customer drops out of it with the second customer.

Once ten prompts have shared a role it is sure, and every prompt that holds its text is of it, however much is written around that. Ten prompts that are like no other, because each holds a long text that was looked up, make a role of what they share, and where they share nothing they count together for their tools.

Two fixed prompts can look alike and still be two roles. A role that is not sure yet therefore parts into its single prompts when one of them comes back on a day on which another came too, which the name of a new customer or the date of a day does not do. A prompt with ten labelled sessions of its own never joins another one.

The gateway keeps hashes of the runs in its ledger, with a key that it makes from its own secret, and never the words, so what it knows outlives a restart. It works out the role of each prompt text once, and each prompt of a session keeps its role until the session ends, because the labels of a session count for the role that its requests had.

Some prompts can't be recognized, and the gateway says so when too many of them look like new roles. When more than half of an app's last 50 sessions had a role that was never seen before, there is a warning in the log, in a metric, on the admin pages and among the anomalies of the daily summary, and each tells the operator to have the app name its roles, in the `NewRoleWatch` class (`src/switchyard/execution/roles.py`, lines 143–184). The first 50 sessions of an app don't count, because on a new install every role is new.

Over the same 200 draws the default meets all 23 limits that the owner set for it beforehand, which the `prompt_checks` function works out (`src/switchyard/bench/cold_start.py`, lines 940–974). With a customer's name or a date in the prompt 13 of 600 sessions fail for 0.60 cents each, which is what a prompt that never changes comes to, and the same holds for six roles that share one set of tools and differ in one sentence, of which no session counts for another role. With 40 or 400 words of looked-up text 15 sessions fail for 0.61 cents each. An app whose prompts share nothing was warned by session 76 in every draw, and one whose prompts never change in none.

We also played it through the real gateway with fake models, as the review had, on 8 new installs that each stopped and started again halfway, which we did not publish. In the median 14 of 600 sessions failed with a customer's name in the prompt, where the review had counted 64, and 14.5 with a written date, where it had counted 58. With the same prompt every time 13.5 failed, and the review had counted 14.

An older ledger keeps what it has learned. On a copy of our own, which holds 36,000 requests, the router started with the same sums of labels as before the upgrade, and each of the seven roles that had a label kept its name.

The first time that the gateway sees a prompt it takes 1.8 ms in the mean to work out its role when 40 of its 400 words were looked up, and 2.8 ms when 400 of 4,000 were, on the laptop that we build on. After that it is a look at a table.

## Alternatives considered
We compared other rules in replays of 16 draws, which we did not publish.

The review had tried a simpler one, by which a prompt joins the known role with the same tools when it holds at least 80% of that role's runs. It needs no second step and does as well with a name or a date, but it takes six fixed roles for one when they stand behind 300 words that they share, where 19 sessions then fail for 0.87 cents each and not 14 for 0.59. It also never matches a prompt whose looked-up text is longer than a quarter of the rest. We added the limit of five words in a row for the first and the roles that ten prompts make for the second.

The tools alone would also do for looked-up text, and then the easy roles that share their tools with the hard one go to the dear model with it, so 18 sessions fail for 0.89 cents each. The first 30 words of a prompt say nothing where the name stands at the start or where all roles of an app begin alike. An app could also be made to name its roles in every case, but then the flaw would stay in every app that doesn't know of it.

We played the details of customers, which the consequences below tell of, only after the first replay with the new rule was published, and we tried two changes for them. By the first a prompt that holds the text of a role counts for it also when it comes back, once 40 different prompts have shown that text. Over 104 draws 28 of 600 sessions then fail with the details of 50 customers. But an app with 60 fixed roles on one set of tools pays 0.84 cents a session and not 0.51, because its prompts count for one role as well, and nothing was to change for prompts that never do.

By the second a role that came only once before counts as new too. The gateway would then warn nine of ten new apps that have 50 fixed prompts with nothing in common, and an app with fixed prompts must never get the warning. So we took neither.

## Consequences
What the rule gives up first is roles that hardly differ. Two fixed prompts with the same tools that hold each other, because they differ in only a few words here and there, count as one role until one of them comes back on a day on which the other came too, and two that never do so stay one. Ten or more of them, or some that also hold a name, can stay one as well.

For an app with 30 fixed roles on one set of tools something does change, then, although its prompts never do. 13 of 600 sessions count for a role that is mostly another one, and 28.7 fail, where 28.5 did.

Text that was looked up costs something too. Its role is known once ten of its prompts have come, and until then each is a role of its own. Where several roles share their tools they count together at first, which is 40 of 600 sessions for six of them. Documents that come back are worse, because two prompts with the same document are more like each other than like the rest of their role. 40 of 600 sessions fail then, where 67 did.

The details of a customer are the worst of all when few customers come back often. A prompt that comes back with much text of its own counts as a fixed one, because nothing in the number of its sessions tells the two apart. With the name, the address, the plan and the last orders of one of 50 customers in each prompt, 54 of 600 sessions fail, where 56 did, so the rule is worth next to nothing there. In replays of 104 draws that we did not publish 37 fail with 200 customers, and 19 with 1,000, of whom hardly any comes back so soon.

The gateway seldom warns of either, because such a prompt is soon not new any more. It did in 6% of the draws with documents and in 9% of those with customers.

Some other prompts are taken for the wrong role as well. A name of more than five words counts as looked-up text. Customers who come back on the same day keep a role each until ten of them have come, and so do the dates of an app that writes the local date in several time zones. Only the first and the last thousand words of a prompt are compared. Instructions in the user's message are not read at all, so the requests that carry them are one role for each set of tools, as they always were.

In all of these cases the app should name its roles, which starts a new record for each of them. An app with very many roles may get the warning while it is new, because its roles really are new then. A prompt of an older ledger with fewer than ten labelled sessions may join another role, and its labels do not count for it until it has a role of its own again.

The key of the hashes comes from `SWITCHYARD_KEY_PEPPER`, so the runs in a ledger do not let anybody test a guess of a customer's name. A gateway without that variable keeps what it knows of an app in memory only, unless it stores that app's full content anyway, and learns it again after a restart, as every gateway does after a change of the variable.

The name of a role is still a hash without a key, of the first prompt that it had, because the labels of an older ledger go by that. Somebody who knows all the rest of that prompt can therefore confirm the customer's name in it. That was so for every prompt before, and it is now for a few of each role, which are the first one, the latest one and those of a role that is not sure yet.

What the gateway knows of the roles has a table of its own in the ledger, and an older release refuses to start on a ledger that has it. Whoever may want to go back should copy the files of the ledger before the upgrade.
