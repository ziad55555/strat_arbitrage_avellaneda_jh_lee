# Gross Sizing : Natural vs Target — Impact sur le Sharpe

## Observation

Le passage du mode `"natural"` au mode `"target"` améliore la stationnarité de l'exposition brute, mais dégrade le ratio de Sharpe. Il s'agit d'un effet **fondamental de la construction de portefeuille**, non d'un bug.

## Pourquoi le Sharpe baisse

En mode `"natural"`, la stratégie dispose d'une **optionalité implicite** :
- Beaucoup de signaux actifs → gross élevée → fort déploiement de capital
- Peu de signaux actifs → gross faible → la stratégie reste en retrait

Cette sélectivité constitue en réalité une **source d'alpha** : le capital n'est déployé que lorsque les signaux sont suffisamment nombreux et potentiellement robustes.

En mode `"target"`, cette optionalité est supprimée :

$$\text{Sharpe} = \frac{\mathbb{E}[r]}{\sigma(r)}$$

- **$\sigma(r)$** : stable → objectif atteint ✓  
- **$\mathbb{E}[r]$** : baisse, car lorsqu'il n'y a que 3-4 signaux actifs, le rescaling **gonfle artificiellement** ces positions pour atteindre la cible de gross. On prend alors de grosses positions sur des signaux potentiellement faibles → bruit → pertes sur ces périodes → chute de la moyenne des rendements.

## Trade-off fondamental

|  | Natural | Target |
|---|---|---|
| Gross exposure | variable | stable |
| Volatilité des rendements | non-stationnaire | stationnaire |
| Déploiement du capital | sélectif | forcé |
| Sharpe | meilleur | dégradé |
| Stationnarité du PnL | non | oui |

## Conclusion

Le passage en mode `"target"` revient à **échanger de la performance contre de la stationnarité**. La solution industrielle à ce problème consiste à élargir l'univers d'investissement (50+ actifs) afin que la gross cible soit presque toujours atteignable sans avoir à forcer des positions sur des signaux faibles. Avec un univers de 13 actifs seulement, ce compromis est structurellement inévitable.