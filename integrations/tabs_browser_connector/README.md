# Tabs minutes comparison 0.5.6

The connector reads the signed-in TabsNBA projections page in the background while
the props dashboard is open in Chrome. It reads the displayed rotation, OUT labels,
stat totals, slate date, publication time and scenario. It never changes saved plays
or minutes.

## Quick sync
Click the T on the dashboard to return to automatic mode and check immediately.
Alerts and Lineups can also request an immediate check. A check shows … followed
by OK for a fresh read or ! for a problem. Hover over the icon for details.
On Projections, the T still pins the exact page and shows ON. After an extension
reload, refresh the dashboard and any open source pages once.

Automatic mode can read multiple Projections tabs. It prefers today's newest
unedited All games release. Conflicting releases with the same timestamp need
an independent background read or an explicit selection. The connector never
refreshes your own pages or overwrites a scenario to get a newer release.

## Set up

1. Use Chrome 116 or later. For an existing install, open Manage Extensions and
   click **Reload** on **Tabs minutes comparison**. Refresh any already-open
   Projections tab and the props dashboard after reloading the extension.
   For a first installation, use
   Developer mode and **Load unpacked** on this folder.
2. Stay signed in to TabsNBA in that Chrome profile. Refresh the props dashboard
   and select **TabsNBA minutes comparison → Browser connection**.
3. Look for **Connected · Open tab** or **Connected · Background sync** and
   the source publication time. The newest eligible All games view takes priority.
   Otherwise the hidden reader waits for TabsNBA to confirm it is ready before
   requesting any data. If it cannot load, use the fallback below.

The dashboard checks projections every 30 seconds. The hidden page is reused for up to five
minutes and released after two minutes without requests. A manual refresh checks
the current table. Only TabsNBA can publish newer numbers.

## Projected starters

The dashboard also checks the five starters listed for each team on the
current Eastern slate. It reads [Lineups](https://app.tabsnba.com/#lineups) directly
every 30 seconds, independently of The Feed and the minutes release. Check
**Role Changes → Starting lineups** for the source of each starting five. Confirmed groups take priority. An incomplete or
unmatched group leaves the approved rotation in place. Only names, matchup,
slate date and lineup status are used. Minutes and saved picks stay intact.

## Early injury alerts

With Browser connection selected, choose **All games on this slate**, **Selected game**
or **Off** under Injury alerts in Top Sportsbook Edges. The connector checks the
signed-in [The Feed](https://app.tabsnba.com/#alerts) page every five seconds while
alerts are active for upcoming games. It reuses a separate background page so searches,
projection scenarios and unpublished minutes do not interfere. If embedding fails,
open Alerts without a search filter. Chrome may throttle background tabs.

The connector extracts only tagged player names, teams, matchup details, times and
explicit availability updates from the last 30 minutes. Full news text stays on the
page. The dashboard matches these to the Eastern slate and its 15-minute alert rule.
Early alerts can trigger the existing voice option. NBA confirmations clear the
pending notice without repeating it. Different NBA statuses still trigger alerts.
The Feed never changes projections, minutes, role approvals or plays.

## Scenarios and fallback

For a specific If/Then scenario, open TabsNBA Projections, choose the scenario and
click the extension there. **ON** marks the selected tab. Keep that tab open while
using the scenario. The reader restores the original view after reading the full
projection table. Use All games, no filters, no personal edits and Showdown CPT off
for full coverage. Click the extension on the props dashboard to return to automatic
sync. Closing a selected custom scenario retains its saved comparison for the slate
until you reconnect or resume automatic sync.

If Chrome or TabsNBA blocks embedded access, the connector can use one existing
Projections tab automatically. If none is open and the dashboard reports
**Background sync unavailable**, click the **T** extension on the dashboard.
It opens one inactive Projections tab without switching focus. Leave it open for
the 30-second checks. Closing it stops this fallback until you choose it again.
With multiple tabs, explicitly select one. If the
session expired, sign in to TabsNBA again. CSV upload is also available.
When the source says no projections yet, the dashboard reports how it reached
Tabs and the release time, if shown. No minutes or stats are inferred.

## Freshness and privacy

- Only a verified update within two hours can pass the minutes and stat checks.
  Each team's last validated rotation remains saved in the dashboard browser
  for that date and opponent. An older or partial reply cannot overwrite a newer
  complete rotation.
- If your first read comes late, you can explicitly use a complete same-day
  publication up to 12 hours old as saved minutes. The original timestamp stays
  visible. Live checks remain pending until a fresh publication arrives.
- Access is limited to Projections, Lineups and Alerts on app.tabsnba.com and the dashboard
  at cktest2.streamlit.app. Chrome's offscreen document loads the normal site.
  No cookies, credentials, hidden data, downloads or browsing history are read.
- The extension keeps the chosen tab ID and custom scenario slate date in
  Chrome session storage. The dashboard stores validated backups in local storage
  and uses them in the private Streamlit session. No data is committed to the repo.
  Disable the extension to stop the connection.
